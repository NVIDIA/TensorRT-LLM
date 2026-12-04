# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU unit tests for trtllm.engine.v1 (v1.1) over ZeroMQ.

Covers:
  - Transport layer: binary HMAC frame format (magic=0x53), constant-time verification,
    tamper/wrong-key/truncation rejection, strict zero-pickle mode (StrictProtoWireError),
    TLLM_SERVE_ENGINE_ZMQ env modes (0/off/auto/strict), InMemoryZmqQueue + optional real pyzmq.
  - Feature families end-to-end (encode -> HMAC frame -> decode -> consume):
      1. prompt_tokens, encoder_input_tokens, multimodal (MEDIA + PREPROCESSED + CAP-20
         io_options/processor_options + INLINE / SHM / BLOB_FETCH large tensors + item_metadata)
      2. SamplingParams all 22 optional/repeated/enum fields (incl. sparse logit_bias & dense bias)
      3. StopParams all 7 fields (max_tokens, min_tokens, end_id, pad_id, ignore_eos, stop & bad)
      4. OutputOptions (logprobs, logprob_rank, prompt_logprobs inline/SHM/Blob/sharded,
         context/generation logits, encoder_output, routed_experts, additional_context/generation,
         metrics, return_expanded_prompt)
      5. n / best_of / beam search (num_sequences, beam_width, num_return_beams, beam_width_array,
         length_penalty, early_stopping, diversity_rate, replace_from)
      6. GuidedDecoding all 6 kinds (json_schema, json_object, regex, ebnf_grammar,
         structural_tag, choice), LoRA (LoraRef), named logits_processors,
         and UnsupportedCallableError on arbitrary Python callable in strict mode
      7. SchedulingParams 6 fields + queue_age_us + TraceContext
      8. KvParams (cache_salt, KvRetention incl. TokenRangeRetention, KvHints incl. KvHintAction)
      9. Disaggregated serving: see test_zmq_wire_disagg.py
     10. CancelBatch (explicit handles/reasons + all_flag + consumed_frame_seq)
     11. Columnar output Frame + duck-typed ZmqStepResponse compatibility with GenerationResult
     12. Strict zero-pickle invariant assertion: pickle_fallbacks == 0 across all strict flows.
  - Executor integration: ZeroMqQueue raw-frame lane (HMAC before return, strict rejection
    before pickle.loads), proxy / worker bridges, _incoming_requests, the batching sender.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import pickle  # Only used in negative tests to synthesize a foreign 0x80 pickle frame
import struct
import types
from typing import Optional

import pytest

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.executor.utils import FRONTEND_ID_SHIFT
from tensorrt_llm.executor.zmq_wire import (
    FRAME_MAGIC,
    ChannelTag,
    FrameAuthError,
    FrameFormatError,
    InMemoryZmqQueue,
    LocalBlobStore,
    RawTensor,
    StrictProtoWireError,
    UnsupportedCallableError,
    ZmqFinishReason,
    ZmqLogprob,
    ZmqRawSocketWrapper,
    ZmqStepResponse,
    ZmqStepResult,
    decode_cancel_batch,
    decode_prompt_logprobs,
    decode_step_frame,
    decode_submit_batch,
    encode_cancel_batch,
    encode_generation_requests,
    encode_prompt_logprobs,
    encode_step_responses,
    get_zmq_wire_mode,
    is_raw_proto_frame,
    materialize_embedding_bias,
    pack_raw_frame,
    unpack_raw_frame,
)

pytestmark = pytest.mark.cpu_only

try:
    import zmq as _pyzmq

    HAS_PYZMQ = True
except ImportError:
    _pyzmq = None
    HAS_PYZMQ = False


# ============================================================================
# Helper mock types matching GenerationRequest / SamplingParams / etc.
# ============================================================================


def _make_f32_tensor(
    shape: tuple[int, ...], vals: list[float], device: Optional[int] = None
) -> RawTensor:
    return RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=shape,
        data=struct.pack(f"<{len(vals)}f", *vals),
        device=device,
    )


def _make_i16_tensor(shape: tuple[int, ...], vals: list[int]) -> RawTensor:
    return RawTensor(
        dtype=pb.common_pb2.DTYPE_I16,
        shape=shape,
        data=struct.pack(f"<{len(vals)}h", *vals),
    )


def _make_i64_tensor(shape: tuple[int, ...], vals: list[int]) -> RawTensor:
    return RawTensor(
        dtype=pb.common_pb2.DTYPE_I64,
        shape=shape,
        data=struct.pack(f"<{len(vals)}q", *vals),
    )


@dataclasses.dataclass
class _MockSamplingParams:
    end_id: Optional[int] = 2
    pad_id: Optional[int] = 0
    max_tokens: Optional[int] = 64
    min_tokens: Optional[int] = None
    ignore_eos: bool = False
    stop_token_ids: Optional[list[int]] = None
    _stop_word_ids: Optional[list[list[int]]] = None
    bad_token_ids: Optional[list[int]] = None
    _bad_word_ids: Optional[list[list[int]]] = None
    n: int = 1
    best_of: Optional[int] = None
    use_beam_search: bool = False
    num_return_beams: Optional[int] = None
    beam_width_array: Optional[list[int]] = None
    temperature: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    top_p_decay: Optional[float] = None
    top_p_min: Optional[float] = None
    top_p_reset_ids: Optional[int] = None
    min_p: Optional[float] = None
    seed: Optional[int] = None
    repetition_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    prompt_ignore_length: Optional[int] = None
    no_repeat_ngram_size: Optional[int] = None
    length_penalty: Optional[float] = None
    early_stopping: Optional[int] = None
    beam_search_diversity_rate: Optional[float] = None
    embedding_bias: object = None
    logit_bias: object = None
    logprobs_mode: str = "raw"
    logprobs: Optional[int] = None
    logprob_rank: Optional[bool] = None
    prompt_logprobs: Optional[int] = None
    return_context_logits: bool = False
    return_generation_logits: bool = False
    return_encoder_output: bool = False
    return_routed_experts: bool = False
    additional_context_outputs: Optional[list[str]] = None
    additional_generation_outputs: Optional[list[str]] = None
    additional_model_outputs: Optional[list[str]] = None
    return_perf_metrics: bool = False
    return_time_breakdown: bool = False
    return_decoding_stats: bool = False
    return_expanded_prompt: bool = False
    guided_decoding: object = None
    logits_processor: object = None
    logits_processors: Optional[list[object]] = None
    apply_batched_logits_processor: bool = False
    thinking_budget: object = None
    _decoder_output_token_prefix: tuple[int, ...] = ()


@dataclasses.dataclass
class _MockGenerationRequest:
    prompt_token_ids: list[int]
    sampling_params: _MockSamplingParams
    id: int = 1
    request_id: str = "req-1"
    encoder_input_token_ids: Optional[list[int]] = None
    streaming: bool = False
    priority: float = 0.5
    queue_age_us: Optional[int] = None
    lora_request: object = None
    scheduling_params: object = None
    conversation_params: object = None
    cache_salt: Optional[str] = None
    kv_cache_retention_config: object = None
    kv_hints: object = None
    trace_headers: Optional[dict[str, str]] = None
    disaggregated_params: object = None
    multimodal_params: object = None
    thinking_budget: object = None
    logits_processors: Optional[list[object]] = None


class ThinkingBudgetLogitsProcessor:
    """Matches real ThinkingBudgetLogitsProcessor attribute contract."""

    def __init__(self, budget: int, start_ids: list[int], end_ids: list[int]) -> None:
        self.thinking_token_budget = budget
        self.reasoning_start_token_ids = start_ids
        self.reasoning_end_token_ids = end_ids

    def __call__(self, *args: object, **kwargs: object) -> None:
        pass


# ============================================================================
# 1. Transport Layer: Binary HMAC Framing, Tamper Rejection, Strict Mode
# ============================================================================


def test_env_mode_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TLLM_SERVE_ENGINE_ZMQ", raising=False)
    assert get_zmq_wire_mode() == "auto"
    for val, expected in [
        ("0", "off"),
        ("off", "off"),
        ("auto", "auto"),
        ("1", "auto"),
        ("strict", "strict"),
        ("STRICT", "strict"),
    ]:
        monkeypatch.setenv("TLLM_SERVE_ENGINE_ZMQ", val)
        assert get_zmq_wire_mode() == expected
    monkeypatch.setenv("TLLM_SERVE_ENGINE_ZMQ", "bogus")
    with pytest.raises(ValueError, match="TLLM_SERVE_ENGINE_ZMQ"):
        get_zmq_wire_mode()


def test_raw_hmac_frame_pack_unpack_and_tamper_rejection() -> None:
    key = os.urandom(32)
    payload = b"\x0a\x05hello\x10\x2a"
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 42, payload, key)

    assert raw[0] == FRAME_MAGIC == 0x53
    assert raw[1] == int(ChannelTag.CLIENT_MESSAGE)
    assert is_raw_proto_frame(raw) is True
    assert is_raw_proto_frame(pickle.dumps({"a": 1})) is False

    tag, sub_tag, out_payload = unpack_raw_frame(raw, key)
    assert tag == ChannelTag.CLIENT_MESSAGE
    assert sub_tag == 42
    assert out_payload == payload

    # Wrong HMAC key rejected
    with pytest.raises(FrameAuthError):
        unpack_raw_frame(raw, b"wrong" * 7)

    # Bit-flip in payload rejected
    tampered_payload = bytearray(raw)
    tampered_payload[7] ^= 0x01
    with pytest.raises(FrameAuthError):
        unpack_raw_frame(bytes(tampered_payload), key)

    # Bit-flip in header sub_tag rejected
    tampered_hdr = bytearray(raw)
    tampered_hdr[2] ^= 0x80
    with pytest.raises(FrameAuthError):
        unpack_raw_frame(bytes(tampered_hdr), key)

    # Bit-flip in MAC rejected
    tampered_mac = bytearray(raw)
    tampered_mac[-1] ^= 0xFF
    with pytest.raises(FrameAuthError):
        unpack_raw_frame(bytes(tampered_mac), key)

    # Truncated frame rejected
    with pytest.raises(FrameFormatError):
        unpack_raw_frame(raw[:20], key)

    # Wrong magic rejected
    bad_magic = bytes([0x80]) + raw[1:]
    with pytest.raises(FrameFormatError):
        unpack_raw_frame(bad_magic, key)


def test_strict_mode_rejects_pickle_frames_and_tracks_counters() -> None:
    key = os.urandom(32)
    q_cli, q_srv = InMemoryZmqQueue.make_pair()
    w_cli = ZmqRawSocketWrapper(q_cli, key, mode="strict")
    w_srv = ZmqRawSocketWrapper(q_srv, key, mode="strict")

    # Send a foreign pickle payload (starts with 0x80) directly
    foreign_pickle = pickle.dumps({"evil": "payload"})
    w_cli.send_raw_bytes(foreign_pickle)

    with pytest.raises(StrictProtoWireError):
        w_srv.recv_frame(timeout=1.0)
    assert w_srv.pickle_fallbacks == 0

    # Strict send_with_fallback also raises
    with pytest.raises(StrictProtoWireError):
        w_cli.send_with_fallback({"legacy": 1}, reason="test")
    assert w_cli.pickle_fallbacks == 0

    # In auto mode, fallback increments pickle_fallbacks and uses configured parser
    w_srv_auto = ZmqRawSocketWrapper(
        q_srv, key, mode="auto", pickle_recv_fallback=lambda raw: {"fallback_len": len(raw)}
    )
    w_cli.send_raw_bytes(foreign_pickle)
    kind, obj = w_srv_auto.recv_frame(timeout=1.0)
    assert kind == "pickle"
    assert obj == {"fallback_len": len(foreign_pickle)}
    assert w_srv_auto.pickle_fallbacks == 1


# ============================================================================
# 2. All 14 Table 3-1 Feature Families End-to-End over Strict ZMQ Session
# ============================================================================


def test_all_sampling_22_fields_and_stop_7_fields_and_output_options_roundtrip() -> None:
    # Sparse embedding_bias tuple -> proto repeated LogitBias
    sparse_bias = ((1, 1.5), (3, -2.25))
    sp = _MockSamplingParams(
        end_id=2,
        pad_id=0,
        max_tokens=128,
        min_tokens=4,
        ignore_eos=False,
        stop_token_ids=[99],
        _stop_word_ids=[[50, 51]],
        bad_token_ids=[77],
        _bad_word_ids=[[88, 89]],
        n=2,
        best_of=4,
        use_beam_search=True,
        num_return_beams=2,
        beam_width_array=[2, 4],
        temperature=0.75,
        top_k=40,
        top_p=0.92,
        top_p_decay=0.99,
        top_p_min=0.05,
        top_p_reset_ids=13,
        min_p=0.02,
        seed=123456789,
        repetition_penalty=1.15,
        presence_penalty=0.3,
        frequency_penalty=0.4,
        prompt_ignore_length=8,
        no_repeat_ngram_size=3,
        length_penalty=1.2,
        early_stopping=1,
        beam_search_diversity_rate=0.5,
        embedding_bias=sparse_bias,
        logprobs_mode="processed",
        logprobs=5,
        logprob_rank=True,
        prompt_logprobs=3,
        return_context_logits=True,
        return_generation_logits=True,
        return_encoder_output=True,
        return_routed_experts=True,
        additional_context_outputs=["hidden_ctx"],
        additional_generation_outputs=["hidden_gen"],
        return_perf_metrics=True,
        return_time_breakdown=True,
        return_decoding_stats=True,
        return_expanded_prompt=True,
    )
    req = _MockGenerationRequest(
        id=101,
        request_id="req-full-sampling",
        prompt_token_ids=[1, 10, 20, 30],
        encoder_input_token_ids=[5, 6, 7],
        sampling_params=sp,
        streaming=True,
        priority=0.85,
        queue_age_us=4200,
        lora_request={"adapter_id": 7, "name": "sql-lora", "path": "/models/sql", "format": "nemo"},
        scheduling_params=types.SimpleNamespace(
            attention_dp_rank=3,
            attention_dp_relax=False,
            agent_hierarchy=[("root", 1), ("tool", 42)],
            subagent_affinity_id="aff-xyz",
        ),
        conversation_params=types.SimpleNamespace(conversation_id="conv-999"),
        cache_salt="tenant-alpha",
        kv_cache_retention_config=types.SimpleNamespace(
            token_range_retention_configs=[
                types.SimpleNamespace(token_start=0, token_end=16, priority=90, duration_ms=5000),
                types.SimpleNamespace(
                    token_start=16, token_end=None, priority=50, duration_ms=None
                ),
            ],
            decode_retention_priority=70,
            decode_duration_ms=3000,
            transfer_mode=1,  # GDS
            directory="/nvme/kv",
        ),
        kv_hints={
            "protocol_version": "0.1",
            "message_id": "msg-01",
            "extra_env_tag": "keep-me",
            "actions": [
                {
                    "action_id": "act-1",
                    "action_type": "kv.prefetch",
                    "action_version": "1",
                    "payload": {"blocks": [1, 2, 3]},
                    "custom_flag": True,
                }
            ],
        },
        trace_headers={
            "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "tracestate": "nv=1",
        },
        thinking_budget={"budget": 256, "start_tokens": [1001], "end_tokens": [1002, 1003]},
        logits_processors=["custom_proc_a", "custom_proc_b"],
    )

    cmsg = encode_generation_requests([req], strict=True)
    decoded_list = decode_submit_batch(
        pb.session_pb2.ClientMessage.FromString(cmsg.SerializeToString())
    )
    assert len(decoded_list) == 1
    d = decoded_list[0]

    # Verify prompt & encoder tokens
    assert d.handle == 101
    assert d.request_id == "req-full-sampling"
    assert d.prompt_tokens == [1, 10, 20, 30]
    assert d.encoder_input_tokens == [5, 6, 7]
    assert d.streaming is True
    assert d.queue_age_us == 4200

    # Verify all 22 SamplingParams fields
    s = d.sampling
    assert s["num_sequences"] == 1
    assert s["beam_width"] == 4
    assert s["num_return_beams"] == 2
    assert s["beam_width_array"] == [2, 4]
    assert math.isclose(s["temperature"], 0.75, rel_tol=1e-6)
    assert s["top_k"] == 40
    assert math.isclose(s["top_p"], 0.92, rel_tol=1e-6)
    assert math.isclose(s["top_p_decay"], 0.99, rel_tol=1e-6)
    assert math.isclose(s["top_p_min"], 0.05, rel_tol=1e-6)
    assert s["top_p_reset_ids"] == 13
    assert math.isclose(s["min_p"], 0.02, rel_tol=1e-6)
    assert s["seed"] == 123456789
    assert math.isclose(s["repetition_penalty"], 1.15, rel_tol=1e-6)
    assert math.isclose(s["presence_penalty"], 0.3, rel_tol=1e-6)
    assert math.isclose(s["frequency_penalty"], 0.4, rel_tol=1e-6)
    assert s["prompt_ignore_length"] == 8
    assert s["no_repeat_ngram_size"] == 3
    assert math.isclose(s["length_penalty"], 1.2, rel_tol=1e-6)
    assert s["early_stopping"] == 1
    assert math.isclose(s["beam_search_diversity_rate"], 0.5, rel_tol=1e-6)
    assert s["logit_bias"] == [(1, 1.5), (3, -2.25)]
    assert s["logprobs_mode"] == "processed"

    # Verify all 7 StopParams fields
    st = d.stop
    assert st["max_tokens"] == 128
    assert st["min_tokens"] == 4
    assert st["end_id"] == 2
    assert st["pad_id"] == 0
    assert st["ignore_eos"] is False
    assert st["sequences"] == [[99], [50, 51]]
    assert st["bad_sequences"] == [[77], [88, 89]]

    # Verify OutputOptions
    o = d.output
    assert o["logprobs"] == 5
    assert o["logprob_rank"] is True
    assert o["prompt_logprobs"] == 3
    assert o["tensors"] == {
        "context_logits": True,
        "generation_logits": True,
        "encoder_output": True,
        "routed_experts": True,
        "additional_context": ["hidden_ctx"],
        "additional_generation": ["hidden_gen"],
    }
    assert o["metrics"] == {"perf": True, "time_breakdown": True, "decoding_stats": True}
    assert o["return_expanded_prompt"] is True

    # Verify LoRA and named logits processors
    assert d.lora == {"adapter_id": 7, "name": "sql-lora", "path": "/models/sql", "format": "nemo"}
    assert not hasattr(d, "thinking_budget")
    assert d.logits_processors == ["custom_proc_a", "custom_proc_b"]

    # Verify SchedulingParams + TraceContext
    assert math.isclose(d.sched["priority"], 0.85, rel_tol=1e-6)
    assert d.sched["attention_dp_rank"] == 3
    assert d.sched["attention_dp_relax"] is False
    assert d.sched["agent_hierarchy"] == [("root", 1), ("tool", 42)]
    assert d.sched["subagent_affinity_id"] == "aff-xyz"
    assert d.sched["conversation_id"] == "conv-999"
    assert d.trace == {
        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "tracestate": "nv=1",
    }

    # Verify KvParams (salt + retention + hints)
    assert d.kv["cache_salt"] == "tenant-alpha"
    assert len(d.kv["retention"]["ranges"]) == 2
    assert d.kv["retention"]["ranges"][0] == {
        "token_start": 0,
        "token_end": 16,
        "priority": 90,
        "duration_ms": 5000,
    }
    assert d.kv["retention"]["decode_priority"] == 70
    assert d.kv["retention"]["transfer_mode"] == 1
    assert d.kv["retention"]["directory"] == "/nvme/kv"
    assert d.kv["hints"]["protocol_version"] == "0.1"
    assert d.kv["hints"]["extra_fields"] == {"extra_env_tag": "keep-me"}
    assert d.kv["hints"]["actions"][0]["payload"] == {"blocks": [1, 2, 3]}
    assert d.kv["hints"]["actions"][0]["extra_fields"] == {"custom_flag": True}


def test_guided_decoding_all_6_kinds_and_callable_rejection() -> None:
    guided_cases = [
        (
            {"json_schema": {"type": "object", "properties": {"a": {"type": "integer"}}}},
            "json_schema",
        ),
        ({"json_object": True}, "json_object"),
        ({"regex": r"[A-Z]{3}-\d{4}"}, "regex"),
        ({"ebnf_grammar": 'root ::= "yes" | "no"'}, "ebnf_grammar"),
        ({"structural_tag": '{"type":"triggered_tags"}'}, "structural_tag"),
        ({"choice": ["alpha", "beta", "gamma"]}, "choice"),
    ]
    reqs = [
        _MockGenerationRequest(
            id=i + 1,
            prompt_token_ids=[1, 2, 3],
            sampling_params=_MockSamplingParams(guided_decoding=gd),
        )
        for i, (gd, _k) in enumerate(guided_cases)
    ]
    cmsg = encode_generation_requests(reqs, strict=True)
    decoded = decode_submit_batch(cmsg)
    assert len(decoded) == 6
    for idx, (_gd, expected_kind) in enumerate(guided_cases):
        assert decoded[idx].guided["kind"] == expected_kind
    assert decoded[5].guided["choices"] == ["alpha", "beta", "gamma"]

    # The proxy consumes its built-in thinking processor before invoking the wire codec.
    tb_proc = ThinkingBudgetLogitsProcessor(64, [151667], [151668])
    tb_req = _MockGenerationRequest(
        id=99,
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(logits_processor=tb_proc),
    )
    with pytest.raises(UnsupportedCallableError):
        encode_generation_requests([tb_req], strict=True)

    # Arbitrary Python callable logits_processor MUST raise UnsupportedCallableError in strict mode
    bad_req = _MockGenerationRequest(
        id=100,
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(
            logits_processor=lambda rid, logits, tids, sp, cid: None
        ),
    )
    with pytest.raises(UnsupportedCallableError):
        encode_generation_requests([bad_req], strict=True)


def test_multimodal_media_and_preprocessed_inline_shm_blob() -> None:
    blobs = LocalBlobStore()

    # 1. MEDIA mode with URL, inline bytes, BlobLocation, and CAP-20 io_options/processor_options
    media_blob = blobs.put_blob(b"FAKE-VIDEO-BYTES-1234567890", session_id=1, handle=201)
    req_media = _MockGenerationRequest(
        id=201,
        prompt_token_ids=[1, 32000, 32001, 5],
        sampling_params=_MockSamplingParams(return_expanded_prompt=True),
        multimodal_params={
            "media": [
                {
                    "modality": "image",
                    "url": "https://example.invalid/cat.png",
                    "mime_type": "image/png",
                    "uuid": "u-img-1",
                    "placeholder_index": 0,
                },
                {
                    "modality": "audio",
                    "data": b"\x00\x01\x02\x03",
                    "mime_type": "audio/wav",
                    "placeholder_index": 1,
                },
                {
                    "modality": "video",
                    "blob": media_blob,
                    "mime_type": "video/mp4",
                    "placeholder_index": 2,
                },
            ],
            "io_options": {"video.num_frames": 8, "image.do_resize": True},
            "processor_options": {"max_pixels": 1003520, "fps": 2.5},
        },
    )
    cmsg_m = encode_generation_requests([req_media], blob_store=blobs, session_id=1, strict=True)
    dec_m = decode_submit_batch(cmsg_m, blob_store=blobs, session_id=1)[0]
    assert dec_m.mm["mode"] == "media"
    assert len(dec_m.mm["media"]) == 3
    assert dec_m.mm["media"][0]["url"] == "https://example.invalid/cat.png"
    assert dec_m.mm["media"][0]["uuid"] == "u-img-1"
    assert dec_m.mm["media"][1]["data"] == b"\x00\x01\x02\x03"
    assert dec_m.mm["media"][2]["data"] == b"FAKE-VIDEO-BYTES-1234567890"
    assert dec_m.mm["io_options"] == {"video.num_frames": 8, "image.do_resize": True}
    assert dec_m.mm["processor_options"] == {"max_pixels": 1003520, "fps": 2.5}

    # 2. PREPROCESSED mode across INLINE, SHM, and BLOB_FETCH deliveries
    pixel_tensor = _make_f32_tensor((2, 4), [float(i) for i in range(8)])
    emb_tensor = _make_f32_tensor((4, 3), [float(i) * 0.5 for i in range(12)])
    mm_input = types.SimpleNamespace(
        multimodal_hashes=[[1, 2, 3, 4, 5, 6, 7, 8]],
        multimodal_positions=[4],
        multimodal_lengths=[16],
        multimodal_uuids=["img-uuid-0"],
        multimodal_item_run_cu_offsets=[0, 2],
        multimodal_run_positions=[4, 12],
        multimodal_run_lengths=[8, 8],
    )
    item_meta = types.SimpleNamespace(
        item_refs=[("image", 0)],
        encoder_token_lengths=[16],
        output_embedding_lengths=[16],
        input_partitions={
            "image": {
                "pixel_values": types.SimpleNamespace(item_axis=0, item_lengths=(2,)),
            }
        },
    )
    req_pre = _MockGenerationRequest(
        id=202,
        prompt_token_ids=[1, 2, 3, 4] + [999] * 16,
        sampling_params=_MockSamplingParams(),
        multimodal_params={
            "multimodal_input": mm_input,
            "multimodal_data": {
                "image": {"pixel_values": pixel_tensor, "grid_thw": [1, 2, 2]},
                "multimodal_encoder_item_metadata": item_meta,
            },
            "embeddings": [(0, emb_tensor)],
        },
    )

    for delivery_mode in (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ):
        cmsg_p = encode_generation_requests(
            [req_pre],
            blob_store=blobs,
            session_id=1,
            delivery_pref=(delivery_mode,),
            max_inline_bytes=1024 if delivery_mode == pb.common_pb2.TENSOR_DELIVERY_INLINE else 0,
            strict=True,
        )
        # Verify actual wire location kind matches requested delivery
        mi0 = cmsg_p.submit_batch.requests[0].mm.model_inputs[0]
        if mi0.path == "image.pixel_values":
            loc = mi0.tensor.WhichOneof("location")
            expected_loc = {
                pb.common_pb2.TENSOR_DELIVERY_INLINE: "inline_bytes",
                pb.common_pb2.TENSOR_DELIVERY_SHM: "shm",
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH: "blob",
            }[delivery_mode]
            assert loc == expected_loc

        dec_p = decode_submit_batch(
            cmsg_p,
            blob_store=blobs,
            session_id=1,
            unlink_shm=(delivery_mode == pb.common_pb2.TENSOR_DELIVERY_SHM),
        )[0]
        assert dec_p.mm["mode"] == "preprocessed"
        assert dec_p.mm["items"][0]["hash_i32"] == [1, 2, 3, 4, 5, 6, 7, 8]
        assert dec_p.mm["items"][0]["run_positions"] == [4, 12]
        assert dec_p.mm["model_inputs"]["image.grid_thw"] == [1, 2, 2]
        assert dec_p.mm["model_inputs"]["image.pixel_values"].reshape(-1).tolist() == [
            float(i) for i in range(8)
        ]
        assert dec_p.mm["embeddings"][0]["tensor"].reshape(-1).tolist() == [
            float(i) * 0.5 for i in range(12)
        ]
        assert dec_p.mm["item_metadata"]["item_refs"] == [("image", 0)]
        assert dec_p.mm["item_metadata"]["partitions"][0]["item_lengths"] == [2]


def test_step_frame_beam_replace_stop_index_logprobs_prompt_logprobs_perf_spec_tensors() -> None:
    blobs = LocalBlobStore()

    # PromptLogprobs: inline + SHM + BLOB_FETCH + sharded has_more
    plp_entries = [
        {10: ZmqLogprob(-0.1, 1), 11: ZmqLogprob(-1.2, 2)},
        {20: ZmqLogprob(-0.3, 1), 21: ZmqLogprob(-2.0, 2)},
        {30: ZmqLogprob(-0.5, 3), 31: ZmqLogprob(-0.2, 1)},
    ]
    plp_ids = [10, 20, 30]
    for mode_deliv, max_inl in [
        (pb.common_pb2.TENSOR_DELIVERY_INLINE, 0),
        (pb.common_pb2.TENSOR_DELIVERY_SHM, 1),
        (pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH, 1),
    ]:
        enc_plp = encode_prompt_logprobs(
            plp_entries,
            plp_ids,
            start=2,
            has_more=True,
            max_inline_bytes=max_inl,
            delivery_pref=(mode_deliv,),
            blob_store=blobs,
            session_id=1,
            handle=401,
        )
        dec_plp = decode_prompt_logprobs(
            enc_plp,
            blob_store=blobs,
            session_id=1,
            unlink_shm=(mode_deliv == pb.common_pb2.TENSOR_DELIVERY_SHM),
        )
        assert dec_plp["start"] == 2
        assert dec_plp["count"] == 3
        assert dec_plp["has_more"] is True
        assert dec_plp["ids"] == [10, 20, 30]
        assert dec_plp["entries"][2][30].rank == 3
        assert math.isclose(dec_plp["entries"][0][10].logprob, -0.1, rel_tol=1e-5)

    # Full step response with beam replace_from, stop_index, logprobs, streaming OutputTensor,
    # routed_experts, context_logits, encoder_output, perf timing, time_breakdown, spec stats
    ctx_logits = _make_f32_tensor((3, 4), [float(i) for i in range(12)])
    gen_logits_seg = _make_f32_tensor((2, 4), [float(i) * 0.25 for i in range(8)])
    enc_out = _make_f32_tensor((2, 2), [1.0, 2.0, 3.0, 4.0])
    routed_exp = _make_i16_tensor((2, 2), [0, 3, -1, 1])

    rsp = ZmqStepResponse(
        client_id=401,
        request_id=7777,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            sequence_index=1,
            output_token_ids=[[100, 101]],
            cum_log_probs=[-0.75],
            log_probs=[
                [
                    {100: ZmqLogprob(-0.25, 1), 200: ZmqLogprob(-1.1, 2)},
                    {101: ZmqLogprob(-0.5, 2), 201: ZmqLogprob(-0.4, 1)},
                ]
            ],
            finish_reasons=[ZmqFinishReason.STOP_WORDS],
            stop_index=1,
            replace_from=0,
            row_flags=wc.ROW_FLAG_FIRST_ROW | wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
            prompt_len=3,
            effective_max_tokens=16,
            max_tokens_clamped=True,
            expanded_prompt_tokens=[1, 2, 3, 4],
            prompt_logprobs={"entries": plp_entries, "ids": plp_ids, "start": 0},
            context_logits=ctx_logits,
            encoder_output=enc_out,
            routed_experts=routed_exp,
            additional_context_outputs={"ctx_feat": _make_f32_tensor((2,), [9.0, 8.0])},
            streaming_tensor_ranges=[
                (pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS, "", (0, 2), gen_logits_seg)
            ],
            cached_tokens=2,
            decoding_iter=5,
            avg_decoded_tokens_per_iter=1.8,
            per_pos_drafted=[5, 4],
            per_pos_accepted=[4, 2],
            spec_dec_totals=(6, 9),
            request_perf_metrics={
                "host_accept_ns": 1000,
                "first_scheduled_us": 60,
                "first_token_us": 200,
                "last_token_us": 950,
                "kv_transfer_start_us": 70,
                "kv_transfer_end_us": 120,
                "kv_transfer_bytes": 4096,
                "kv_blocks": {"allocated": 8, "new_blocks": 6, "reused": 2, "missed": 6},
                "kv_cache_hit_rate": 0.25,
                "first_iter": 10,
                "last_iter": 15,
            },
            time_breakdown_metrics={
                "steps": [
                    {
                        "iter": 11,
                        "forward_start_us": 100,
                        "forward_end_us": 150,
                        "sample_start_us": 150,
                        "sample_end_us": 160,
                        "gpu_forward_ms": 0.45,
                        "gpu_sample_ms": 0.05,
                        "token_us": 165,
                    }
                ],
                "ctx_chunks": [],
                "ctx_gpu_forward_ms": 1.2,
                "ctx_gpu_sample_ms": 0.1,
            },
        ),
    )

    err_rsp = ZmqStepResponse(
        client_id=402,
        request_id=7778,
        error_msg="grammar compile failed",
        error_info={
            "code": int(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT),
            "field": "guided.ebnf_grammar",
        },
    )

    srv_msg = encode_step_responses(
        [rsp, err_rsp],
        frame_seq=7,
        iter_first=10,
        iter_last=15,
        tensor_delivery=(pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,),
        max_inline_bytes=0,
        blob_store=blobs,
        session_id=1,
    )
    out_list = decode_step_frame(srv_msg, blob_store=blobs, session_id=1)
    assert len(out_list) == 2

    # Verify normal row
    o0 = out_list[0]
    assert o0.client_id == 401 and o0.request_id == 7777 and not o0.has_error()
    r0 = o0.result
    assert r0.is_final is True and r0.is_request_done is True
    assert r0.sequence_index == 1
    assert r0.output_token_ids == [[100, 101]]
    assert r0.stop_index == 1
    assert r0.replace_from == 0
    assert r0.cum_log_probs == pytest.approx([-0.75])
    assert r0.log_probs[0][0][100].logprob == pytest.approx(-0.25)
    assert r0.log_probs[0][1][101].rank == 2
    assert r0.cached_tokens == 2
    assert r0.decoding_iter == 5
    assert r0.avg_decoded_tokens_per_iter == pytest.approx(1.8)
    assert r0.per_pos_drafted == [5, 4]
    assert r0.per_pos_accepted == [4, 2]
    assert r0.spec_dec_totals == (6, 9)
    assert r0.request_perf_metrics["kv_transfer_bytes"] == 4096
    assert r0.request_perf_metrics["kv_blocks"]["reused"] == 2
    assert r0.time_breakdown_metrics["ctx_gpu_forward_ms"] == pytest.approx(1.2)
    assert r0.time_breakdown_metrics["steps"][0]["iter"] == 11
    assert r0.context_logits.reshape(-1).tolist() == [float(i) for i in range(12)]
    assert r0.generation_logits.reshape(-1).tolist() == pytest.approx(
        [float(i) * 0.25 for i in range(8)]
    )
    assert r0.encoder_output.reshape(-1).tolist() == [1.0, 2.0, 3.0, 4.0]
    assert r0.routed_experts.reshape(-1).tolist() == [0, 3, -1, 1]
    assert r0.additional_context_outputs["ctx_feat"].reshape(-1).tolist() == [9.0, 8.0]
    assert r0.expanded_prompt_tokens == [1, 2, 3, 4]
    assert r0.max_tokens_clamped is True
    assert r0.streaming_tensor_ranges[0][2] == (0, 2)

    # Verify error row
    o1 = out_list[1]
    assert o1.client_id == 402 and o1.has_error()
    assert o1.error_msg == "grammar compile failed"
    assert o1.error_info["code"] == int(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT)
    assert o1.error_info["field"] == "guided.ebnf_grammar"


# ============================================================================
# 3. CancelBatch, Multi-Frontend Routing, Backlog Merge & Backpressure
# ============================================================================


def test_cancel_batch_round_trip() -> None:
    h0 = (0 << FRONTEND_ID_SHIFT) | 11
    cb = decode_cancel_batch(
        encode_cancel_batch(
            [h0], reason=pb.common_pb2.CANCEL_REASON_STOP_STRING, consumed_frame_seq=1
        )
    )
    assert cb.cancels == [(h0, int(pb.common_pb2.CANCEL_REASON_STOP_STRING))]
    assert cb.consumed_frame_seq == 1
    assert cb.all is False

    # Also test cancel_batch(all_flag=True) roundtrip
    cb_all = decode_cancel_batch(
        encode_cancel_batch(
            all_flag=True, all_reason=pb.common_pb2.CANCEL_REASON_SHUTDOWN, consumed_frame_seq=9
        )
    )
    assert cb_all.all is True
    assert cb_all.all_reason == int(pb.common_pb2.CANCEL_REASON_SHUTDOWN)
    assert cb_all.consumed_frame_seq == 9


# ============================================================================
# 4. ControlService (all 13 RPCs + 8 Admin subcommands) & BlobService (3 RPCs)
# ============================================================================


def test_materialize_embedding_bias() -> None:
    # Sparse logit_bias -> dense embedding_bias materialization roundtrip
    bias_tensor = materialize_embedding_bias([(1, 1.5), (3, -2.25)], vocab_size=5)
    assert bias_tensor.shape == (5,)
    assert bias_tensor.reshape(-1).tolist() == pytest.approx([0.0, 1.5, 0.0, -2.25, 0.0])


class _CapQueue:
    """Records the frames sent on a queue."""

    def __init__(self, hmac_key: bytes) -> None:
        self.hmac_key = hmac_key
        self.sent: list[bytes] = []

    def send_raw(self, raw: bytes) -> None:
        self.sent.append(raw)


def _fake_worker(**kwargs: object) -> types.SimpleNamespace:
    popped: list[int] = []
    attrs: dict[str, object] = dict(
        result_queue=None,
        frontend_result_queues=None,
        _refused_client_ids=set(),
        _has_background_error=lambda: False,
        _pop_result=popped.append,
        popped=popped,
    )
    attrs.update(kwargs)
    return types.SimpleNamespace(**attrs)


def test_selfreview_zmq_security_and_correctness_regressions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regressions for K2, K7, K12, K13, K21, K26, K32."""
    import hmac

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.ipc import RawServeEngineFrame, ZeroMqQueue
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        worker_decode_raw_frame,
        worker_publish_responses,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        proxy_decode_raw_frame,
        proxy_send_request,
    )

    # K13 & K32: ZeroMqQueue._parse_data verifies HMAC BEFORE returning raw 0x53 frame,
    # ignores 0x53 when serve_engine_wire_enabled=False, and blocks pickle when strict=True.
    def _make_dummy_q(*, enabled: bool, strict: bool, hmac_key: bytes | None) -> ZeroMqQueue:
        q = ZeroMqQueue.__new__(ZeroMqQueue)
        q.socket = None
        q.context = None
        q.use_hmac_encryption = hmac_key is not None
        q.hmac_key = hmac_key
        q._serve_engine_wire_enabled = enabled
        q._serve_engine_wire_strict = strict
        return q

    key = b"k" * 32
    payload = bytes([FRAME_MAGIC, int(ChannelTag.CLIENT_MESSAGE)]) + b"\x00" * 16
    good_sig = hmac.new(key, payload, hashlib.sha256).digest()
    forged_sig = b"\x00" * 32

    # Non-opt-in queue with HMAC MUST reject forged 0x53 frame
    q_plain = _make_dummy_q(enabled=False, strict=False, hmac_key=key)
    with pytest.raises(RuntimeError, match="HMAC"):
        q_plain._parse_data(payload + forged_sig)

    # Opt-in queue with HMAC MUST reject forged 0x53 frame and accept valid 0x53 frame
    q_opt = _make_dummy_q(enabled=True, strict=True, hmac_key=key)
    with pytest.raises(RuntimeError, match="HMAC"):
        q_opt._parse_data(payload + forged_sig)
    assert q_opt._parse_data(payload + good_sig) == RawServeEngineFrame(payload + good_sig)

    # K32: strict queue MUST reject pickled payload BEFORE pickle.loads!
    pickled_body = pickle.dumps({"evil": True})
    pickled_sig = hmac.new(key, pickled_body, hashlib.sha256).digest()
    with pytest.raises(StrictProtoWireError):
        q_opt._parse_data(pickled_body + pickled_sig)

    # K12 & K26: LocalBlobStore removes session_id=0 wildcard, randomizes blob_id, rejects negative bounds
    lbs = LocalBlobStore()
    loc_a = lbs.put_blob(b"alpha-data", session_id=10)
    loc_b = lbs.put_blob(b"beta-data", session_id=20)
    assert loc_a.blob_id != 1 or loc_b.blob_id != 2
    with pytest.raises(PermissionError):
        lbs.get_blob(loc_a.blob_id, session_id=0)
    with pytest.raises(PermissionError):
        lbs.get_blob(loc_a.blob_id, session_id=20)
    with pytest.raises(ValueError):
        lbs.get_blob(loc_a.blob_id, session_id=10, offset=-1)
    with pytest.raises(ValueError):
        lbs.get_blob(loc_a.blob_id, session_id=10, length=-1)
    assert lbs.release(session_id=0, blob_ids=[loc_a.blob_id]) == 0
    assert lbs.get_blob(loc_a.blob_id, session_id=10)[0] == b"alpha-data"

    # K2: Non-beam n > 1 responses stay separate in proxy_decode_raw_frame and is_final only on request_done
    n2_frame = encode_step_responses(
        [
            ZmqStepResponse(
                client_id=50,
                request_id=50,
                result=ZmqStepResult(
                    sequence_index=0,
                    output_token_ids=[[100]],
                    is_final=True,
                    is_request_done=False,
                    finish_reasons=[ZmqFinishReason.END_ID],
                    row_flags=wc.ROW_FLAG_SEQ_FINAL,
                ),
            ),
            ZmqStepResponse(
                client_id=50,
                request_id=50,
                result=ZmqStepResult(
                    sequence_index=1,
                    output_token_ids=[[200]],
                    is_final=False,
                    is_request_done=False,
                    finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                    row_flags=0,
                ),
            ),
        ],
        frame_seq=1,
    )
    raw_n2 = pack_raw_frame(
        ChannelTag.SERVER_MESSAGE, 0, n2_frame.SerializeToString(), hmac_key=key
    )
    non_beam_results = {
        50: types.SimpleNamespace(sampling_params=_MockSamplingParams(use_beam_search=False))
    }
    decoded_n2 = proxy_decode_raw_frame(raw_n2, hmac_key=key, results_map=non_beam_results)
    assert len(decoded_n2) == 2
    assert [r.result.sequence_index for r in decoded_n2] == [0, 1]
    assert decoded_n2[0].result.is_final is False
    assert decoded_n2[1].result.is_final is False

    # K7: StartProfileRequest / StopProfileRequest round-trip in strict mode
    monkeypatch.setenv("TLLM_SERVE_ENGINE_ZMQ", "strict")

    from tensorrt_llm.executor.request import StartProfileRequest, StopProfileRequest

    start_req = StartProfileRequest(
        output_dir="/tmp/prof",
        start_step=1,
        num_steps=3,
        activities=["cpu"],
        ack_addr=("inproc://ack-start", b"\xab" * 16),
    )
    stop_req = StopProfileRequest(ack_addr=("inproc://ack-stop", None))

    cap_q = _CapQueue(key)
    assert proxy_send_request(cap_q, start_req, mode="strict") is True
    assert proxy_send_request(cap_q, stop_req, mode="strict") is True
    assert len(cap_q.sent) == 2
    dec_start = worker_decode_raw_frame(cap_q.sent[0], hmac_key=key)
    dec_stop = worker_decode_raw_frame(cap_q.sent[1], hmac_key=key)
    assert len(dec_start) == 1 and type(dec_start[0]).__name__ == "StartProfileRequest"
    assert dec_start[0].ack_addr == ("inproc://ack-start", b"\xab" * 16)
    assert len(dec_stop) == 1 and type(dec_stop[0]).__name__ == "StopProfileRequest"
    assert dec_stop[0].ack_addr == ("inproc://ack-stop", None)

    # K21: Multi-frontend worker_publish_responses clamps out-of-range frontend_id without IndexError
    lane0 = _CapQueue(key)
    lane1 = _CapQueue(key)
    fake_worker = _fake_worker(frontend_result_queues=[lane0, lane1])
    monkeypatch.setattr(base_worker, "_maybe_wrap_response", lambda _worker, r: r)
    out_of_range_cid = (99 << FRONTEND_ID_SHIFT) | 7
    published = worker_publish_responses(
        fake_worker,
        [
            ZmqStepResponse(
                client_id=out_of_range_cid,
                request_id=7,
                result=ZmqStepResult(output_token_ids=[[42]], is_final=True, is_request_done=True),
            )
        ],
        mode="strict",
    )
    assert published is True
    assert len(lane0.sent) + len(lane1.sent) == 1


def test_encode_step_responses_deserializes_lazy_llm_result() -> None:
    """Regression for Z5: LlmResult._result bytes must be deserialized before reading finish_reasons."""

    class _InnerResult:
        def __init__(self) -> None:
            self.output_token_ids = [[42, 43]]
            self.finish_reasons = [ZmqFinishReason.END_ID]
            self.sequence_index = 0
            self.decoding_iter = 2
            self.avg_decoded_tokens_per_iter = 1.0
            self.context_phase_params = None
            self.request_perf_metrics = None

    class _LazyLlmResult:
        def __init__(self) -> None:
            self._result: bytes | _InnerResult = b"serialized-cpp-result"
            self.is_final = True
            self.cached_tokens = 0
            self.cum_log_probs = None
            self.log_probs = None
            self.per_pos_drafted = None
            self.per_pos_accepted = None
            self.spec_dec_totals = None
            self.ctx_usage = None
            self.remote_tail_start = None
            self.time_breakdown_metrics = None
            self.context_logits = None
            self.generation_logits = None
            self.encoder_output = None
            self.additional_context_outputs = None
            self.additional_generation_outputs = None

        def deserialize(self) -> None:
            self._result = _InnerResult()

        def __getattr__(self, item: str) -> object:
            return getattr(self._result, item)

    @dataclasses.dataclass
    class _LazyRsp:
        client_id: int = 901
        request_id: int = 901
        error_msg: Optional[str] = None
        result: _LazyLlmResult = dataclasses.field(default_factory=_LazyLlmResult)

        def has_error(self) -> bool:
            return self.error_msg is not None

    smsg = encode_step_responses([_LazyRsp()], frame_seq=1, iter_first=1, iter_last=1)
    decoded = decode_step_frame(smsg)
    assert len(decoded) == 1
    assert decoded[0].result is not None
    assert decoded[0].result.is_final is True
    assert decoded[0].result.output_token_ids == [[42, 43]]
    assert decoded[0].result.finish_reasons[0].name == ZmqFinishReason.END_ID.name


# ============================================================================
# 5. Real pyzmq end-to-end tests (skipped only if pyzmq absent)
# ============================================================================


# ============================================================================
# 6. Executor integration
# ============================================================================


def test_ipc_frame_constants_match_transport() -> None:
    from tensorrt_llm.executor import ipc
    from tensorrt_llm.executor.zmq_wire import transport

    assert ipc.SERVE_ENGINE_FRAME_MAGIC == transport.FRAME_MAGIC
    assert ipc.SERVE_ENGINE_MIN_FRAME_SIZE == transport.MIN_FRAME_SIZE
    assert ipc.SERVE_ENGINE_CHANNEL_TAGS == frozenset(int(t) for t in ChannelTag)


def _real_generation_request(*, client_id: int = 21) -> object:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import SamplingParams

    req = GenerationRequest(
        [5, 6, 7],
        sampling_params=SamplingParams(max_tokens=8, temperature=0.5),
    )
    req.set_id(client_id)
    return req


def test_proxy_send_request_round_trip() -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
        worker_decode_raw_frame,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request

    key = os.urandom(32)
    reset_global_wire_stats()

    q = _CapQueue(key)
    assert proxy_send_request(q, _real_generation_request(), mode="off") is False
    assert q.sent == []

    assert proxy_send_request(q, _real_generation_request(), mode="auto") is True
    assert len(q.sent) == 1 and is_raw_proto_frame(q.sent[0])
    (decoded,) = worker_decode_raw_frame(q.sent[0], key)
    assert isinstance(decoded, GenerationRequest)
    assert decoded.id == 21
    assert list(decoded.prompt_token_ids) == [5, 6, 7]
    assert decoded.sampling_params.max_tokens == 8
    assert decoded.sampling_params.temperature == pytest.approx(0.5)
    assert decoded.disaggregated_params is None

    assert get_global_wire_stats()["pickle_fallbacks"] == 0

    # The batching sender owns the socket: the frame goes through its send().
    sender = types.SimpleNamespace(items=[])
    sender.send = sender.items.append
    assert proxy_send_request(q, _real_generation_request(), mode="strict", request_sender=sender)
    assert len(q.sent) == 1 and len(sender.items) == 1
    reset_global_wire_stats()


def test_incoming_requests_raw_frames_and_strict_rejection() -> None:
    from tensorrt_llm.executor.ipc import RawServeEngineFrame
    from tensorrt_llm.executor.request import CancellingRequest
    from tensorrt_llm.executor.worker import _incoming_requests

    key = os.urandom(32)

    class _ListQueue:
        hmac_key = key

        def __init__(self, messages: list[object]) -> None:
            self._messages = list(messages)

        def get(self) -> object:
            return self._messages.pop(0)

    cancel = encode_cancel_batch([33], reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
    cancel_frame = RawServeEngineFrame(
        pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cancel.SerializeToString(), key)
    )
    sentinel_frame = RawServeEngineFrame(pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, 0, b"", key))

    items = list(
        _incoming_requests(
            _ListQueue(["a", cancel_frame, sentinel_frame, "after sentinel"]),
            serve_engine_wire_mode="auto",
        )
    )
    assert items[0] == "a"
    assert isinstance(items[1], CancellingRequest) and items[1].id == 33
    assert len(items) == 2

    with pytest.raises(StrictProtoWireError):
        list(
            _incoming_requests(
                _ListQueue([[pickle.dumps("x")], None]), serve_engine_wire_mode="strict"
            )
        )


def test_request_sender_keeps_raw_frames_in_order() -> None:
    import queue as _queue

    from tensorrt_llm.executor.ipc import RawServeEngineFrame
    from tensorrt_llm.llmapi.engine_client.proxy import _RequestSender

    class _RecordingQueue:
        def __init__(self) -> None:
            self.events: list[tuple[str, object]] = []

        def put(self, batch: list[bytes]) -> None:
            self.events.append(("put", list(batch)))

        def send_raw(self, data: bytes) -> None:
            self.events.append(("raw", data))

        def put_noblock(self, obj: object, retry: int = 1) -> None:
            self.events.append(("put_noblock", obj))

    rq = _RecordingQueue()
    sender = _RequestSender(rq, _queue.Queue(), serve_engine_wire_mode="off")
    sender.send(b"p1")
    sender.send(RawServeEngineFrame(b"r1"))
    sender.send(b"p2")
    sender.send(b"p3")
    assert sender.close(timeout=5.0, send_sentinel=True) is False
    flat = []
    for kind, val in rq.events:
        if kind == "put":
            flat.extend(("p", v) for v in val)
        else:
            flat.append((kind, val))
    assert flat == [("p", b"p1"), ("raw", b"r1"), ("p", b"p2"), ("p", b"p3"), ("put_noblock", None)]


@pytest.mark.parametrize("mode", ["auto", "strict"])
def test_executor_queues_round_trip_over_real_sockets(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A request and its response cross real ZeroMqQueue / FusedIpcQueue sockets as frames."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.ipc import FusedIpcQueue, IpcQueue, RawServeEngineFrame
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.worker import _incoming_requests
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        reset_global_wire_stats,
        send_shutdown_sentinel,
        worker_publish_responses,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        proxy_decode_raw_frame,
        proxy_send_request,
    )

    flags = dict(serve_engine_wire_enabled=True, serve_engine_wire_strict=mode == "strict")
    reset_global_wire_stats()
    proxy_req = IpcQueue(is_server=True, name="t_proxy_request_queue", **flags)
    worker_req = IpcQueue(
        proxy_req.address, is_server=False, name="t_worker_request_queue", **flags
    )
    proxy_res = FusedIpcQueue(
        is_server=True, fuse_message=False, name="t_proxy_result_queue", **flags
    )
    worker_res = FusedIpcQueue(
        proxy_res.address, is_server=False, fuse_message=False, name="t_worker_result_queue"
    )
    try:
        # A bound PAIR socket blocks on send until its peer connects, so connect both
        # clients before anything is sent.
        worker_req.setup_lazily()
        worker_res.queue.setup_lazily()
        assert proxy_send_request(proxy_req, _real_generation_request(client_id=77), mode=mode)
        send_shutdown_sentinel(proxy_req)
        received = list(_incoming_requests(worker_req, serve_engine_wire_mode=mode))
        assert len(received) == 1 and isinstance(received[0], GenerationRequest)
        assert received[0].id == 77 and list(received[0].prompt_token_ids) == [5, 6, 7]

        monkeypatch.setattr(base_worker, "_maybe_wrap_response", lambda _worker, r: r)
        worker = _fake_worker(result_queue=worker_res)
        rsp = ZmqStepResponse(
            client_id=77,
            request_id=77,
            result=ZmqStepResult(
                output_token_ids=[[8, 9]],
                finish_reasons=[ZmqFinishReason.LENGTH],
                is_final=True,
                is_request_done=True,
            ),
        )
        assert worker_publish_responses(worker, [rsp], mode=mode) is True
        assert worker.popped == [77]
        send_shutdown_sentinel(worker_res)

        frame = proxy_res.get()
        assert isinstance(frame, RawServeEngineFrame)
        decoded = proxy_decode_raw_frame(frame.data, proxy_res.queue.hmac_key)
        assert len(decoded) == 1
        assert decoded[0].client_id == 77
        assert decoded[0].result.output_token_ids == [[8, 9]]
        assert decoded[0].result.is_final is True
        sentinel = proxy_res.get()
        assert proxy_decode_raw_frame(sentinel.data, proxy_res.queue.hmac_key) is None

        if mode == "strict":
            # A pickled message on a strict queue is rejected before pickle.loads.
            worker_res.put(["pickled"])
            with pytest.raises(StrictProtoWireError):
                proxy_res.get()
    finally:
        for q in (worker_req, proxy_req, worker_res, proxy_res):
            q.close()
        reset_global_wire_stats()


class _WordTokenizer:
    """Tokenizes the stop / bad words of the tests below."""

    WORDS = {"\n\nUser:": [11, 12, 13], "!": [7], "bad words": [21, 22]}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self.WORDS[text])


def _send_real_request(req: object, mode: str = "auto", *, worker: object = None) -> object:
    """Send ``req`` like the proxy and rebuild it like rank 0; None if it took the pickle path."""
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request

    key = os.urandom(32)
    q = _CapQueue(key)
    if not proxy_send_request(q, req, mode=mode):
        assert q.sent == []
        return None
    (decoded,) = worker_decode_raw_frame(q.sent[0], key, worker=worker)
    return decoded


def test_multi_token_stop_and_bad_words_rebuild_like_the_pickle_path() -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import SamplingParams

    sp = SamplingParams(max_tokens=8, stop=["\n\nUser:", "!"], stop_token_ids=[5], bad="bad words")
    sp._setup_word_ids(_WordTokenizer())
    req = GenerationRequest([1, 2, 3], sampling_params=sp).set_id(41)
    decoded = _send_real_request(req)
    assert isinstance(decoded, GenerationRequest)
    rebuilt = decoded.sampling_params
    assert sorted(rebuilt._get_stop_words()) == sorted(sp._get_stop_words())
    assert sorted(rebuilt._get_bad_words()) == sorted(sp._get_bad_words())


def test_worker_fails_only_the_request_it_cannot_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.executor.ipc import RawServeEngineFrame
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.worker import _incoming_requests
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    reqs = [_real_generation_request(client_id=cid) for cid in (51, 52)]
    cmsg = encode_generation_requests(reqs, strict=True)
    frame = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cmsg.SerializeToString(), key)

    rebuild = worker_bridge._reconstruct_generation_request

    def _reject_51(dreq: object, worker: object = None) -> object:
        if getattr(dreq, "handle", None) == 51:
            raise ValueError("lora_ckpt_source must be 'hf' or 'nemo'")
        return rebuild(dreq, worker=worker)

    monkeypatch.setattr(worker_bridge, "_reconstruct_generation_request", _reject_51)

    class _ListQueue:
        hmac_key = key

        def __init__(self, items: list[object]) -> None:
            self.items = list(items)

        def get(self) -> object:
            return self.items.pop(0)

    items = list(
        _incoming_requests(
            _ListQueue([RawServeEngineFrame(frame), None]), serve_engine_wire_mode="strict"
        )
    )
    assert isinstance(items[0], ErrorResponse) and items[0].client_id == 51
    assert "lora_ckpt_source" in str(items[0].error_msg)
    assert isinstance(items[1], GenerationRequest) and items[1].id == 52


def test_auto_pickles_a_python_logits_processor_and_strict_rejects_it() -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
    )
    from tensorrt_llm.sampling_params import SamplingParams

    reset_global_wire_stats()
    sp = SamplingParams(
        max_tokens=8, logits_processor=ThinkingBudgetLogitsProcessor(64, [151667], [151668])
    )
    req = GenerationRequest([1, 2, 3], sampling_params=sp).set_id(61)
    assert _send_real_request(req, mode="auto") is None
    assert get_global_wire_stats()["pickle_fallbacks"] == 1
    with pytest.raises(UnsupportedCallableError):
        _send_real_request(req, mode="strict")
    reset_global_wire_stats()


@pytest.mark.parametrize("mode", ["off", "auto", "strict"])
def test_frontend_postprocess_worker_config(mode: str) -> None:
    from tensorrt_llm.executor.utils import PostprocWorkerConfig
    from tensorrt_llm.llmapi.engine_client.proxy import _serve_engine_postproc_config

    config = PostprocWorkerConfig(num_postprocess_workers=2, post_processor_hook="my.Hook")
    frontend, worker = _serve_engine_postproc_config(config, mode)
    assert frontend is config
    assert frontend.num_postprocess_workers == 2
    assert frontend.post_processor_hook == "my.Hook"
    if mode == "off":
        assert worker is config
    else:
        assert worker.num_postprocess_workers == 0

    disabled = PostprocWorkerConfig()
    assert _serve_engine_postproc_config(disabled, mode) == (disabled, disabled)


def test_await_response_helper_ignores_the_env_without_ipc_queues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.executor.base_worker import AwaitResponseHelper

    monkeypatch.setenv("TLLM_SERVE_ENGINE_ZMQ", "strict")
    helper = AwaitResponseHelper(types.SimpleNamespace(enable_postprocess_parallel=False))
    # RPC / Ray workers never get the ZeroMQ IPC result queues, so the wire stays off.
    assert helper.serve_engine_wire_mode == "off"


def _uncarried_cases() -> list[tuple[str, dict[str, object], dict[str, object]]]:
    return [
        ("prompt_adapter_request", {}, dict(prompt_adapter_request=types.SimpleNamespace(id=1))),
    ]


@pytest.mark.parametrize("case", _uncarried_cases(), ids=lambda c: c[0])
def test_fields_without_a_contract_field_take_the_pickle_path(
    case: tuple[str, dict[str, object], dict[str, object]],
) -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
    )
    from tensorrt_llm.sampling_params import SamplingParams

    name, sp_kwargs, req_kwargs = case
    reset_global_wire_stats()
    sp = SamplingParams(max_tokens=8, **sp_kwargs)
    req = GenerationRequest([1, 2, 3], sampling_params=sp, **req_kwargs).set_id(71)
    assert _send_real_request(req, mode="auto") is None
    assert get_global_wire_stats()["pickle_fallbacks"] == 1
    with pytest.raises(StrictProtoWireError, match=name):
        _send_real_request(req, mode="strict")
    reset_global_wire_stats()


@pytest.mark.parametrize(
    "sp_kwargs",
    [
        dict(logprobs=1, logprobs_mode="processed"),
        dict(additional_model_outputs=["hidden_states", "router_logits"]),
        dict(exclude_input_from_output=True, watermarking=None),
    ],
    ids=["logprobs_mode", "additional_model_outputs", "defaults"],
)
def test_carried_output_fields_round_trip(sp_kwargs: dict[str, object]) -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import SamplingParams

    sp = SamplingParams(max_tokens=8, **sp_kwargs)
    req = GenerationRequest([1, 2, 3], sampling_params=sp).set_id(81)
    decoded = _send_real_request(req, mode="strict")
    for name, value in sp_kwargs.items():
        assert getattr(decoded.sampling_params, name) == value, name


@pytest.mark.parametrize("streaming", [False, True])
def test_strict_wire_restores_input_on_frontend(streaming: bool) -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.llmapi.llm import RequestOutput
    from tensorrt_llm.sampling_params import SamplingParams

    req = GenerationRequest(
        [1, 2], sampling_params=SamplingParams(exclude_input_from_output=False), streaming=streaming
    ).set_id(83)
    worker_req = _send_real_request(req, mode="strict")
    assert worker_req.sampling_params.exclude_input_from_output

    result = RequestOutput._from_generation_result(
        GenerationResult(req),
        tokenizer=types.SimpleNamespace(decode=lambda tokens, **_: "".join(map(str, tokens))),
    )
    chunks = [[3], [4]] if streaming else [[3, 4]]
    for i, tokens in enumerate(chunks):
        final = i == len(chunks) - 1
        response = ZmqStepResponse(
            client_id=req.id,
            request_id=req.id,
            result=ZmqStepResult(
                output_token_ids=[tokens],
                is_final=final,
                is_request_done=final,
                finish_reasons=[ZmqFinishReason.LENGTH if final else ZmqFinishReason.NOT_FINISHED],
            ),
        )
        (decoded,) = decode_step_frame(encode_step_responses([response], frame_seq=i + 1))
        result._handle_response(decoded)
        out = result.outputs[0]
        assert out.token_ids_diff == ([1, 2, *tokens] if i == 0 else tokens)
        assert out.text_diff == "".join(map(str, out.token_ids_diff))
    assert result.outputs[0].token_ids == [1, 2, 3, 4]
    assert result.outputs[0].length == 2


def test_auto_wire_does_not_echo_the_prompt_from_a_pickle_request_twice() -> None:
    from tensorrt_llm.bindings.executor import FinishReason
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_publish_responses
    from tensorrt_llm.sampling_params import SamplingParams

    req = GenerationRequest(
        [1, 2],
        sampling_params=SamplingParams(
            exclude_input_from_output=False, logits_processor=lambda *args: None
        ),
    ).set_id(84)
    assert _send_real_request(req, mode="auto") is None
    response = ZmqStepResponse(
        client_id=req.id,
        request_id=req.id,
        result=ZmqStepResult(
            output_token_ids=[[1, 2, 3]],
            is_final=True,
            is_request_done=True,
            finish_reasons=[FinishReason.LENGTH],
        ),
    )
    q = _CapQueue(os.urandom(32))
    worker = _fake_worker(result_queue=q, _wire_request_origins={req.id: False})
    assert not worker_publish_responses(worker, [response], mode="auto")
    assert not q.sent
    result = GenerationResult(req)
    result._handle_response(response)
    assert result.outputs[0].token_ids == [1, 2, 3]
    assert "_wire_prompt_len" not in result.outputs[0].__getstate__()
    assert "_wire_prompt_text" not in result.outputs[0].__getstate__()


def test_single_beam_wire_appends_decoder_prefix_logprobs_once() -> None:
    from tensorrt_llm.bindings.executor import FinishReason
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.sampling_params import SamplingParams

    params = SamplingParams(use_beam_search=True, logprobs=1)
    params._decoder_output_token_prefix = (12,)
    request = GenerationRequest([1, 12], sampling_params=params, streaming=True).set_id(85)
    result = GenerationResult(request)
    for token, finish in [(3, FinishReason.NOT_FINISHED), (4, FinishReason.LENGTH)]:
        result._handle_response(
            ZmqStepResponse(
                client_id=request.id,
                request_id=request.id,
                result=ZmqStepResult(
                    output_token_ids=[[token]],
                    log_probs=[[{token: ZmqLogprob(logprob=-1.0, rank=1)}]],
                    is_final=finish == FinishReason.LENGTH,
                    finish_reasons=[finish],
                ),
            )
        )
    out = result.outputs[0]
    assert out.token_ids == [12, 3, 4]
    assert [lp[token].logprob for token, lp in zip(out.token_ids, out.logprobs)] == [
        0.0,
        -1.0,
        -1.0,
    ]


def test_strict_proxy_continues_builtin_thinking_budget_without_pickle() -> None:
    import threading
    from queue import Queue

    from tensorrt_llm.bindings.executor import FinishReason
    from tensorrt_llm.executor.request import CancellingRequest, GenerationRequest
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
    from tensorrt_llm.llmapi.thinking_budget import (
        ThinkingBudgetLogitsProcessor as BuiltinThinkingBudgetLogitsProcessor,
    )
    from tensorrt_llm.sampling_params import SamplingParams

    class _Proxy:
        _serve_engine_wire_mode = "strict"
        _prompt_tail = None
        _engine_dead = False
        _fatal_error = None
        doing_shutdown = False
        submit = GenerationExecutorProxy.submit
        dispatch_result_task = GenerationExecutorProxy.dispatch_result_task

        def __init__(self) -> None:
            self._get_next_client_id = iter([101, 102]).__next__
            self._results = {}
            self._thinking_requests = {}
            self._thinking_lock = threading.Lock()
            self.result_queue = Queue()
            self.requests = []

        def _send_request(self, request: object) -> None:
            worker_request = _send_real_request(request, mode="strict")
            if isinstance(request, CancellingRequest):
                assert isinstance(worker_request, CancellingRequest)
            else:
                assert isinstance(worker_request, GenerationRequest)
            self.requests.append(worker_request)

        def _start_dispatch_threads(self) -> None:
            pass

        def _handle_background_error(self) -> None:
            pass

        def _get_logprob_params(self, request: GenerationRequest) -> None:
            return None

        def respond(self, cid: int, tokens: list[int], finish: FinishReason) -> None:
            final = finish != FinishReason.NOT_FINISHED
            self.result_queue.put(
                ZmqStepResponse(
                    client_id=cid,
                    request_id=cid,
                    result=ZmqStepResult(
                        output_token_ids=[tokens],
                        is_final=final,
                        is_request_done=final,
                        finish_reasons=[finish],
                    ),
                )
            )
            assert self.dispatch_result_task()

    proxy = _Proxy()
    result = proxy.submit(
        GenerationRequest(
            [1, 28],
            sampling_params=SamplingParams(
                end_id=2,
                max_tokens=5,
                logits_processor=BuiltinThinkingBudgetLogitsProcessor(1, [28], [30, 31]),
            ),
        )
    )
    (phase_one,) = proxy.requests
    assert phase_one.streaming and phase_one.sampling_params.logits_processor is None
    proxy.respond(101, [10, 12], FinishReason.NOT_FINISHED)
    assert len(proxy.requests) == 2
    assert proxy.requests[1].id == 101
    proxy.respond(101, [12], FinishReason.CANCELLED)
    phase_two = proxy.requests[2]
    assert phase_two.id == 102
    assert phase_two.prompt_token_ids == [1, 28, 10, 30, 31]
    assert phase_two.sampling_params.max_tokens == 2
    proxy.respond(102, [20], FinishReason.END_ID)
    result.result()
    assert result.request_id == 101
    assert result.outputs[0].token_ids == [10, 30, 31, 20]
    assert not proxy._results and not proxy._thinking_requests


@pytest.mark.parametrize("watermarking", [None, True, False])
def test_watermarking_and_decoder_prefix_round_trip(watermarking: bool | None) -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import SamplingParams

    sp = SamplingParams(max_tokens=8, watermarking=watermarking)
    sp._decoder_output_token_prefix = (12, 13)
    req = GenerationRequest([1, 12, 13], sampling_params=sp).set_id(82)
    rebuilt = _send_real_request(req, mode="strict").sampling_params
    assert rebuilt.watermarking is watermarking
    assert rebuilt._decoder_output_token_prefix == (12, 13)
    assert rebuilt.max_tokens == 8


@pytest.mark.parametrize(
    "mm_data",
    [
        {"image": {"pixel_values": [1, 2], "aspect_ratio": None}},
        {"image": {"extra": {}}},
        {"image": {"a.b": [1, 2]}},
    ],
    ids=["none", "empty_mapping", "dotted_key"],
)
def test_multimodal_data_without_a_lossless_form_raises(mm_data: dict[str, object]) -> None:
    req = _MockGenerationRequest(
        id=91,
        prompt_token_ids=[1, 2, 3],
        sampling_params=_MockSamplingParams(),
        multimodal_params={"multimodal_data": mm_data},
    )
    with pytest.raises(TypeError):
        encode_generation_requests([req], strict=False)


def test_multimodal_scalar_model_inputs_roundtrip() -> None:
    mm_data = {
        "image": {
            "mm_bidirectional_blocks": True,
            "use_hd": False,
            "num_frames": 8,
            "fps": 2.5,
            "layout": "nhwc",
            "flags": [True, False],
            "tags": ["a", "b"],
        }
    }
    req = _MockGenerationRequest(
        id=90,
        prompt_token_ids=[1, 2, 3],
        sampling_params=_MockSamplingParams(),
        multimodal_params={"multimodal_data": mm_data},
    )
    cmsg = encode_generation_requests([req], strict=True)
    dec = decode_submit_batch(cmsg)[0]
    mi = dec.mm["model_inputs"]
    assert mi["image.mm_bidirectional_blocks"] is True
    assert mi["image.use_hd"] is False
    assert mi["image.num_frames"] == 8 and type(mi["image.num_frames"]) is int
    assert mi["image.fps"] == pytest.approx(2.5) and type(mi["image.fps"]) is float
    assert mi["image.layout"] == "nhwc"
    assert mi["image.flags.__list__.0"] is True
    assert mi["image.flags.__list__.1"] is False
    assert mi["image.tags.__list__.0"] == "a"
    assert mi["image.tags.__list__.1"] == "b"


def test_failed_encode_unlinks_the_shm_it_wrote() -> None:
    pid_prefix = f"trtllm_se_{os.getpid()}_"
    root = wc._shm_root_dir()

    def _segments() -> set[str]:
        return {p.name for p in root.iterdir() if p.name.startswith(pid_prefix)}

    before = _segments()
    req = _MockGenerationRequest(
        id=92,
        prompt_token_ids=[1, 2, 3],
        sampling_params=_MockSamplingParams(),
        multimodal_params={
            "multimodal_data": {
                "image": {
                    "pixel_values": _make_f32_tensor((2, 4), [float(i) for i in range(8)]),
                    "bad_none": None,
                }
            }
        },
    )
    with pytest.raises(TypeError):
        encode_generation_requests(
            [req],
            strict=False,
            delivery_pref=(pb.common_pb2.TENSOR_DELIVERY_SHM,),
            max_inline_bytes=0,
        )
    assert _segments() == before


@pytest.mark.skipif(not HAS_PYZMQ, reason="pyzmq not installed")
def test_shutdown_sentinel_does_not_block_without_a_peer() -> None:
    import threading

    from tensorrt_llm.executor.ipc import IpcQueue
    from tensorrt_llm.executor.zmq_wire.worker_bridge import send_shutdown_sentinel

    assert _pyzmq is not None
    q = IpcQueue(
        is_server=True,
        socket_type=_pyzmq.PAIR,
        name="t_sentinel_no_peer",
        serve_engine_wire_enabled=True,
    )
    try:
        t = threading.Thread(target=send_shutdown_sentinel, args=(q,), daemon=True)
        t.start()
        t.join(timeout=10.0)
        assert not t.is_alive()
    finally:
        q.close()


def test_embedding_bias_sparse_and_dense_validation() -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
    )
    from tensorrt_llm.sampling_params import SamplingParams

    # Sparse negative/OOB indices round-trip as sparse tuple (not materialized on bridge),
    # letting PyExecutor._validate_embedding_bias reject them with the native error.
    sp_sparse = SamplingParams(max_tokens=4, embedding_bias=((42, -0.5), (-1, -2.5), (999999, 1.0)))
    req_sparse = GenerationRequest([1, 2, 3], sampling_params=sp_sparse).set_id(201)
    rebuilt = _send_real_request(req_sparse, mode="strict")
    assert isinstance(rebuilt.sampling_params.embedding_bias, tuple)
    assert rebuilt.sampling_params.embedding_bias == ((42, -0.5), (-1, -2.5), (999999, 1.0))

    from tensorrt_llm.executor.utils import ErrorResponse

    # Trailing zeros are compressed, but the worker still checks the original dense length.
    reset_global_wire_stats()
    sp_dense = SamplingParams(max_tokens=4, embedding_bias=[0.0, 1.5, 0.0, -2.25, 0.0])
    req_dense = GenerationRequest([1, 2, 3], sampling_params=sp_dense).set_id(202)
    rebuilt = _send_real_request(
        req_dense, mode="strict", worker=types.SimpleNamespace(vocab_size=5)
    )
    assert rebuilt.sampling_params.embedding_bias == ((1, 1.5), (3, -2.25))
    for vocab_size in (4, 6):
        invalid = _send_real_request(
            req_dense, mode="strict", worker=types.SimpleNamespace(vocab_size=vocab_size)
        )
        assert isinstance(invalid, ErrorResponse)
        assert f"embedding_bias length 5 must equal vocab_size {vocab_size}" in invalid.error_msg
    sp_dense.embedding_bias = [float("nan")]
    with pytest.raises(StrictProtoWireError, match="values must be finite"):
        _send_real_request(req_dense, mode="strict")
    assert get_global_wire_stats()["pickle_fallbacks"] == 0
    reset_global_wire_stats()

    # Helper-level _extract_logit_bias still sparsifies valid 1D dense lists and rejects non-1D.
    from tensorrt_llm.executor.zmq_wire.codec import _extract_logit_bias

    extracted = _extract_logit_bias(_MockSamplingParams(embedding_bias=[0.0, 1.5, 0.0, -2.25]))
    assert [(e.token_id, e.bias) for e in extracted] == [(1, 1.5), (3, -2.25)]
    with pytest.raises(ValueError, match="1D"):
        _extract_logit_bias(_MockSamplingParams(embedding_bias=[[1.0, 2.0], [3.0, 4.0]]))


def test_streaming_generation_logits_and_additional_outputs_roundtrip() -> None:
    logits = _make_f32_tensor((1, 2, 4), [float(i) * 0.1 for i in range(8)])
    hidden = _make_f32_tensor((2, 3), [float(i) for i in range(6)])
    rsp = ZmqStepResponse(
        client_id=301,
        request_id=301,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[11, 12]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            generation_logits=logits,
            additional_generation_outputs={"hidden_states": hidden},
        ),
    )
    smsg = encode_step_responses([rsp], frame_seq=1)
    decoded = decode_step_frame(smsg)
    assert len(decoded) == 1
    r = decoded[0].result
    assert r.is_final is False
    assert r.generation_logits is not None
    assert tuple(r.generation_logits.shape) == (1, 2, 4)
    assert r.generation_logits.reshape(-1).tolist() == pytest.approx(
        [float(i) * 0.1 for i in range(8)]
    )
    assert r.additional_generation_outputs is not None
    assert tuple(r.additional_generation_outputs["hidden_states"].shape) == (2, 3)


def test_native_time_breakdown_and_perf_metrics_roundtrip() -> None:
    import datetime

    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        _build_native_perf_metrics,
        _build_native_time_breakdown,
        proxy_decode_raw_frame,
    )

    arr_s = 1000.0
    fake_perf = types.SimpleNamespace(
        timing_metrics=types.SimpleNamespace(
            arrival_time=datetime.timedelta(seconds=arr_s),
            first_scheduled_time=datetime.timedelta(seconds=arr_s + 0.01),
            first_token_time=datetime.timedelta(seconds=arr_s + 0.05),
            last_token_time=datetime.timedelta(seconds=arr_s + 0.25),
        ),
        kv_cache_metrics=types.SimpleNamespace(
            num_total_allocated_blocks=10,
            num_new_allocated_blocks=4,
            num_reused_blocks=6,
            num_missed_blocks=4,
            kv_cache_hit_rate=0.0,
        ),
        first_iter=3,
        last_iter=9,
        iter=9,
    )
    native_tb = {
        "step_metrics": [
            {
                "iter": 4,
                "forward_start_time": arr_s + 0.02,
                "forward_end_time": arr_s + 0.03,
                "sample_start_time": arr_s + 0.03,
                "sample_end_time": arr_s + 0.035,
                "token_time": arr_s + 0.04,
                "gpu_forward_time": 1.25,
                "gpu_sample_time": 0.15,
            }
        ],
        "ctx_chunk_metrics": [
            {
                "forward_start_time": arr_s + 0.01,
                "forward_end_time": arr_s + 0.018,
                "sample_start_time": arr_s + 0.018,
                "sample_end_time": arr_s + 0.019,
                "token_time": arr_s + 0.02,
                "gpu_forward_time": 2.5,
                "gpu_sample_time": 0.2,
            }
        ],
        "ctx_gpu_forward_time": 2.5,
        "ctx_gpu_sample_time": 0.2,
    }
    rsp = ZmqStepResponse(
        client_id=302,
        request_id=302,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[55]],
            finish_reasons=[ZmqFinishReason.END_ID],
            request_perf_metrics=fake_perf,
            time_breakdown_metrics=native_tb,
        ),
    )
    key = os.urandom(32)
    smsg = encode_step_responses([rsp], frame_seq=2)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg.SerializeToString(), key)
    out = proxy_decode_raw_frame(raw, key)
    assert len(out) == 1
    res = out[0]._response.result
    tb_out = res.time_breakdown_metrics
    assert len(tb_out["step_metrics"]) == 1
    assert tb_out["step_metrics"][0]["iter"] == 4
    assert tb_out["step_metrics"][0]["gpu_forward_time"] == pytest.approx(1.25)
    assert tb_out["step_metrics"][0]["forward_end_time"] - tb_out["step_metrics"][0][
        "forward_start_time"
    ] == pytest.approx(0.01, abs=1e-4)
    assert len(tb_out["ctx_chunk_metrics"]) == 1
    assert tb_out["ctx_gpu_forward_time"] == pytest.approx(2.5)
    assert tb_out["ctx_gpu_sample_time"] == pytest.approx(0.2)
    rpm = res.request_perf_metrics
    assert rpm.iter == 9
    assert rpm.last_iter == 9
    assert rpm.kv_cache_metrics.kv_cache_hit_rate == pytest.approx(0.6)

    # Also verify standalone helper preserves proto->native key conversion.
    converted = _build_native_time_breakdown(
        {"steps": [{"forward_start_us": 1000, "forward_end_us": 2000}], "ctx_chunks": []},
        base_s=10.0,
    )
    assert converted["step_metrics"][0]["forward_start_time"] == pytest.approx(10.001)
    assert (
        _build_native_perf_metrics({"last_iter": 7, "kv_blocks": {"reused": 3, "missed": 1}}).iter
        == 7
    )


def test_prompt_and_gen_logprobs_out_of_topk_rank_and_native_type() -> None:
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.llmapi.engine_client.result import LogProbsResult, ResponseWrapper
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    # Target token 999 is outside top-2 (ranks 1..2 are 10, 20; target has full-vocab rank 3343).
    prompt_entries = [
        {10: Logprob(-0.1, 1), 20: Logprob(-0.4, 2), 999: Logprob(-9.5, 3343)},
        {30: Logprob(-0.2, 1), 40: Logprob(-0.5, 2)},
    ]
    gen_entries = [[{50: Logprob(-0.05, 1), 60: Logprob(-0.8, 2), 777: Logprob(-7.2, 1500)}]]
    base_rsp = ZmqStepResponse(
        client_id=303,
        request_id=303,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[777]],
            log_probs=gen_entries,
            finish_reasons=[ZmqFinishReason.END_ID],
            row_flags=wc.ROW_FLAG_FIRST_ROW | wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
        ),
    )
    wrapped = ResponseWrapper(base_rsp, LogProbsResult(prompt=prompt_entries), None)
    # Prompt tokens [1, 999] -> offset-1 targets [999, 777] (matches base_worker.py:1961).
    smsg = encode_step_responses(
        [wrapped],
        frame_seq=3,
        prompt_token_ids_by_client={303: [1, 999]},
    )
    dec = decode_step_frame(smsg)[0]
    p0 = dec.result.prompt_logprobs["entries"][0]
    assert set(p0.keys()) == {10, 20, 999}
    assert isinstance(p0[999], Logprob)
    assert p0[10].rank == 1 and p0[20].rank == 2 and p0[999].rank == 3343
    assert p0[999].logprob == pytest.approx(-9.5)
    # Entries[1] did not contain 777; resolved fallback must NOT fabricate a phantom 777 key.
    p1 = dec.result.prompt_logprobs["entries"][1]
    assert set(p1.keys()) == {30, 40}
    assert p1[30].rank == 1 and p1[40].rank == 2
    g0 = dec.result.log_probs[0][0]
    assert set(g0.keys()) == {50, 60, 777}
    assert isinstance(g0[777], Logprob)
    assert g0[50].rank == 1 and g0[60].rank == 2 and g0[777].rank == 1500

    # Regression for C1/C2: streaming chunk 2+ cached prompt_logprobs, rank == k+1, and tied top-k ranks.
    stream_plp_entries = [
        {10: Logprob(-0.1, 1), 20: Logprob(-0.4, 2), 99: Logprob(-0.9, 3)},  # rank == k+1
        {10: Logprob(-1.0, 1), 20: Logprob(-1.0, 2), 88: Logprob(-1.0, 1)},  # tied out-of-top-k
        {
            10: Logprob(-0.5, 1),
            20: Logprob(-0.5, 1),
            100: Logprob(-2.0, 3),
        },  # tied top-k, first_gen=100
    ]
    chunk2_rsp = ResponseWrapper(
        ZmqStepResponse(
            client_id=306,
            request_id=306,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                output_token_ids=[[10]],  # chunk 2 token happens to be in top-2 of entry[-1]
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            ),
        ),
        LogProbsResult(prompt=stream_plp_entries),
        None,
    )
    smsg_chunk2 = encode_step_responses(
        [chunk2_rsp],
        frame_seq=5,
        prompt_token_ids_by_client={306: [1, 99, 88]},
        first_gen_token_by_client={306: 100},
    )
    dec_chunk2 = decode_step_frame(smsg_chunk2)[0].result.prompt_logprobs["entries"]
    assert set(dec_chunk2[0].keys()) == {10, 20, 99} and dec_chunk2[0][99].rank == 3
    assert set(dec_chunk2[1].keys()) == {10, 20, 88}
    assert (
        dec_chunk2[1][10].rank == 1 and dec_chunk2[1][20].rank == 2 and dec_chunk2[1][88].rank == 1
    )
    assert set(dec_chunk2[2].keys()) == {10, 20, 100} and dec_chunk2[2][100].rank == 3

    # Client-side simple_format collapsing for both logprobs and prompt_logprobs.
    simple_rsp = ZmqStepResponse(
        client_id=304,
        request_id=304,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[777]],
            log_probs=[[{777: Logprob(-7.2, 1500)}]],
            finish_reasons=[ZmqFinishReason.END_ID],
            row_flags=wc.ROW_FLAG_FIRST_ROW | wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
        ),
    )
    simple_wrapped = ResponseWrapper(
        simple_rsp,
        LogProbsResult(prompt=[{999: Logprob(-9.5, 3343)}, {777: Logprob(-0.3, 1)}]),
        None,
    )
    key = os.urandom(32)
    smsg_simple = encode_step_responses(
        [simple_wrapped],
        frame_seq=4,
        prompt_token_ids_by_client={304: [1, 999]},
    )
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg_simple.SerializeToString(), key)
    results_map = {
        304: types.SimpleNamespace(
            sampling_params=SamplingParams(
                max_tokens=4,
                logprobs=0,
                logprobs_simple_format=True,
                prompt_logprobs=0,
                prompt_logprobs_simple_format=True,
            )
        )
    }
    decoded_simple = proxy_decode_raw_frame(raw, key, results_map=results_map)
    assert decoded_simple[0]._response.result.log_probs == [[pytest.approx(-7.2)]]
    assert decoded_simple[0].logprobs.prompt == [pytest.approx(-9.5), pytest.approx(-0.3)]


def test_apply_batched_logits_processor_roundtrip() -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import SamplingParams

    sp = SamplingParams(max_tokens=4, apply_batched_logits_processor=True)
    req = GenerationRequest([1, 2, 3], sampling_params=sp).set_id(305)
    rebuilt = _send_real_request(req, mode="strict")
    assert rebuilt.sampling_params.apply_batched_logits_processor is True


def test_r3_selfreview_regressions() -> None:
    """Regressions for R3 self-review Important fixes (C3, C7, C10, C11, C12, C14)."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_publish_responses
    from tensorrt_llm.llmapi.engine_client.zmq_wire import _build_native_time_breakdown
    from tensorrt_llm.sampling_params import SamplingParams

    # C3: sparse embedding_bias with bias == 0.0 must be preserved (so invalid indices still validate).
    sp_zero = SamplingParams(max_tokens=4, embedding_bias=((-1, 0.0), (42, 0.0)))
    rebuilt = _send_real_request(
        GenerationRequest([1, 2], sampling_params=sp_zero).set_id(310), mode="strict"
    )
    assert rebuilt.sampling_params.embedding_bias == ((-1, 0.0), (42, 0.0))

    # C4 (ragged list sub-item): _extract_logit_bias must raise ValueError on ragged lists, not TypeError.
    from tensorrt_llm.executor.zmq_wire.codec import _extract_logit_bias

    with pytest.raises(ValueError, match="1D"):
        _extract_logit_bias(_MockSamplingParams(embedding_bias=[1.0, [2.0]]))

    # C7: pre-built TimeBreakdown proto with perf=None must not raise AttributeError.
    tb_proto = pb.output_pb2.TimeBreakdown(ctx_gpu_forward_ms=1.5)
    rsp_proto = ZmqStepResponse(
        client_id=312,
        request_id=312,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[10]],
            finish_reasons=[ZmqFinishReason.END_ID],
            time_breakdown_metrics=tb_proto,
        ),
    )
    dec_proto = decode_step_frame(encode_step_responses([rsp_proto], frame_seq=6))[0]
    assert dec_proto.result.time_breakdown_metrics["ctx_gpu_forward_ms"] == pytest.approx(1.5)

    # C11: skipped sampler in intermediate ctx_chunk restores sample_*_time as None, not base_s.
    tb_chunk = _build_native_time_breakdown(
        {
            "steps": [],
            "ctx_chunks": [
                {
                    "forward_start_us": 1000,
                    "forward_end_us": 2000,
                    "sample_start_us": 0,
                    "sample_end_us": 0,
                    "token_us": 2500,
                }
            ],
        },
        base_s=100.0,
    )
    assert tb_chunk["ctx_chunk_metrics"][0]["sample_start_time"] is None
    assert tb_chunk["ctx_chunk_metrics"][0]["sample_end_time"] is None

    # C14: worker_publish_responses must NOT pop worker._results before checking queue hmac_key in auto mode.
    popped: list[int] = []
    no_hmac_q = types.SimpleNamespace(hmac_key=None)
    fake_w = types.SimpleNamespace(
        frontend_result_queues=None,
        result_queue=no_hmac_q,
        _refused_client_ids=set(),
        _has_background_error=lambda: False,
        _pop_result=popped.append,
        _results={
            313: types.SimpleNamespace(
                _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 2])
            )
        },
    )
    rsp_no_hmac = ZmqStepResponse(
        client_id=313,
        request_id=313,
        result=ZmqStepResult(is_final=True, is_request_done=True, output_token_ids=[[5]]),
    )
    assert worker_publish_responses(fake_w, [rsp_no_hmac], mode="auto") is False
    assert popped == []


def test_worker_decode_isolates_per_request_decode_failure() -> None:
    """A missing SHM segment or invalid handoff in one request fails only that request."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    good_req = GenerationRequest([1, 2, 3], sampling_params=SamplingParams(max_tokens=4)).set_id(
        502
    )
    cmsg = encode_generation_requests([good_req])
    bad_req = pb.request_pb2.Request(handle=501, request_id="bad-shm", prompt_tokens=[1, 2])
    bad_req.mm.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    mi = bad_req.mm.model_inputs.add(path="image.pixel_values")
    mi.tensor.dtype = pb.common_pb2.DTYPE_F32
    mi.tensor.shape.extend([2])
    mi.tensor.shm.name = "trtllm_se_nonexistent_segment_for_isolation_test"
    mi.tensor.shm.offset = 0
    mi.tensor.shm.size = 8

    # Put the broken request first and the valid request second in the same SubmitBatch.
    valid_proto = pb.request_pb2.Request()
    valid_proto.CopyFrom(cmsg.submit_batch.requests[0])
    del cmsg.submit_batch.requests[:]
    cmsg.submit_batch.requests.extend([bad_req, valid_proto])

    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cmsg.SerializeToString(), key)
    rebuilt = worker_decode_raw_frame(raw, key)
    assert len(rebuilt) == 2
    assert isinstance(rebuilt[0], ErrorResponse)
    assert rebuilt[0].client_id == 501
    assert isinstance(rebuilt[1], GenerationRequest)
    assert rebuilt[1].id == 502


def test_beam_coalescing_uses_request_done_for_is_final() -> None:
    """An early-finishing beam must not finalize a live beam-search request before is_request_done."""
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    # Beam 0 hits END_ID (ROW_FLAG_SEQ_FINAL set) while beam 1 is still NOT_FINISHED and
    # the overall request is NOT done (is_final=False, is_request_done=False).
    live_beam_rsp = ZmqStepResponse(
        client_id=601,
        request_id=601,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[11, 2], [22, 33]],
            finish_reasons=[ZmqFinishReason.END_ID, ZmqFinishReason.NOT_FINISHED],
            replace_from=0,
        ),
    )
    smsg = encode_step_responses([live_beam_rsp], frame_seq=1)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg.SerializeToString(), key)
    results_map = {
        601: types.SimpleNamespace(
            sampling_params=SamplingParams(max_tokens=8, use_beam_search=True, best_of=2)
        )
    }
    (decoded,) = proxy_decode_raw_frame(raw, key, results_map=results_map)
    assert decoded.result.output_token_ids == [[11, 2], [22, 33]]
    assert decoded.result.is_request_done is False
    assert decoded.result.is_final is False

    # When the whole request completes (is_request_done=True), is_final becomes True.
    done_beam_rsp = ZmqStepResponse(
        client_id=601,
        request_id=601,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[11, 2], [22, 33, 2]],
            finish_reasons=[ZmqFinishReason.END_ID, ZmqFinishReason.END_ID],
            replace_from=0,
        ),
    )
    smsg_done = encode_step_responses([done_beam_rsp], frame_seq=2)
    raw_done = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg_done.SerializeToString(), key)
    (decoded_done,) = proxy_decode_raw_frame(raw_done, key, results_map=results_map)
    assert decoded_done.result.is_request_done is True
    assert decoded_done.result.is_final is True


def test_kv_hints_extra_fields_roundtrip_into_snapshot() -> None:
    """KvHints/KvHintAction extra_fields reconstruct flattened into KvHintsSnapshot wire_json."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import SamplingParams

    orig = {
        "protocol_version": "0.1",
        "message_id": "msg-extra",
        "env_ext": "keep-me",
        "actions": [
            {
                "action_id": "a1",
                "action_type": "kv.fetch",
                "action_version": "1",
                "payload": {"k": 1},
                "act_ext": True,
            }
        ],
    }
    req = GenerationRequest(
        [1, 2, 3], sampling_params=SamplingParams(max_tokens=4), kv_hints=orig
    ).set_id(602)
    assert req.kv_hints is not None
    rebuilt = _send_real_request(req, mode="strict")
    assert rebuilt.kv_hints is not None
    env = rebuilt.kv_hints.envelope()
    assert env.protocol_version == "0.1"
    assert env.message_id == "msg-extra"
    assert env.__pydantic_extra__ == {"env_ext": "keep-me"}
    assert env.actions[0].__pydantic_extra__ == {"act_ext": True}


def test_kv_hints_malformed_extra_fields_cannot_clobber_or_crash_worker() -> None:
    """Extra fields cannot overwrite canonical keys, and non-dict extra_fields isolate per request."""
    import json

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    # 1. Attempting to clobber actions/protocol_version/action_id via extra_fields is ignored;
    #    canonical typed fields always win and valid non-canonical extra keys survive.
    clobber_req = pb.request_pb2.Request(handle=603, request_id="clobber", prompt_tokens=[1, 2])
    clobber_req.stop.max_tokens = 4
    clobber_req.kv.hints.protocol_version = "0.1"
    clobber_req.kv.hints.message_id = "msg-safe"
    clobber_req.kv.hints.extra_fields = json.dumps(
        {"actions": "not-a-list", "protocol_version": "9.9", "safe_ext": 42}
    ).encode("utf-8")
    act = clobber_req.kv.hints.actions.add(
        action_id="a1", action_type="kv.fetch", action_version="1"
    )
    act.payload = b'{"k": 1}'
    act.extra_fields = json.dumps({"action_id": "hijacked", "act_safe": "ok"}).encode("utf-8")

    # 2. Non-dict extra_fields (JSON array) must fail only that request as ErrorResponse.
    bad_req = pb.request_pb2.Request(handle=604, request_id="bad-extra", prompt_tokens=[1, 2])
    bad_req.stop.max_tokens = 4
    bad_req.kv.hints.protocol_version = "0.1"
    bad_req.kv.hints.message_id = "msg-bad"
    bad_req.kv.hints.extra_fields = b"[1, 2, 3]"

    good_req = GenerationRequest([1, 2, 3], sampling_params=SamplingParams(max_tokens=4)).set_id(
        605
    )
    cmsg = encode_generation_requests([good_req])
    valid_proto = pb.request_pb2.Request()
    valid_proto.CopyFrom(cmsg.submit_batch.requests[0])
    del cmsg.submit_batch.requests[:]
    cmsg.submit_batch.requests.extend([clobber_req, bad_req, valid_proto])

    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cmsg.SerializeToString(), key)
    rebuilt = worker_decode_raw_frame(raw, key)
    assert len(rebuilt) == 3

    assert isinstance(rebuilt[0], GenerationRequest) and rebuilt[0].id == 603
    env = rebuilt[0].kv_hints.envelope()
    assert env.protocol_version == "0.1"
    assert env.__pydantic_extra__ == {"safe_ext": 42}
    assert env.actions[0].action_id == "a1"
    assert env.actions[0].__pydantic_extra__ == {"act_safe": "ok"}

    assert isinstance(rebuilt[1], ErrorResponse) and rebuilt[1].client_id == 604
    assert isinstance(rebuilt[2], GenerationRequest) and rebuilt[2].id == 605


def test_worker_decode_failure_unlinks_remaining_shm_segments() -> None:
    """When one SHM tensor fails to decode, all remaining SHM segments in that request are unlinked."""
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame

    key = os.urandom(32)
    live_loc = wc.write_shm_bytes(b"\x00" * 16)
    live_path = wc._shm_path_for_name(live_loc.name)
    assert live_path.exists()

    bad_req = pb.request_pb2.Request(handle=606, request_id="multi-shm", prompt_tokens=[1, 2])
    bad_req.mm.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    mi_missing = bad_req.mm.model_inputs.add(path="image.first_missing")
    mi_missing.tensor.dtype = pb.common_pb2.DTYPE_F32
    mi_missing.tensor.shape.extend([2])
    mi_missing.tensor.shm.name = "trtllm_se_nonexistent_first_segment_for_cleanup_test"
    mi_missing.tensor.shm.offset = 0
    mi_missing.tensor.shm.size = 8

    mi_live = bad_req.mm.model_inputs.add(path="image.second_live")
    mi_live.tensor.dtype = pb.common_pb2.DTYPE_F32
    mi_live.tensor.shape.extend([4])
    mi_live.tensor.shm.CopyFrom(live_loc)

    cmsg = pb.session_pb2.ClientMessage(submit_batch=pb.session_pb2.SubmitBatch(requests=[bad_req]))
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cmsg.SerializeToString(), key)
    try:
        (out,) = worker_decode_raw_frame(raw, key)
        assert isinstance(out, ErrorResponse) and out.client_id == 606
        assert not live_path.exists()
    finally:
        if live_path.exists():
            live_path.unlink()


def test_r1_review_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for strict queue guards, KvCacheTransferMode enum, SHM cleanup, timing, and state reset."""
    import datetime

    from tensorrt_llm.bindings import executor as tllm
    from tensorrt_llm.executor.ipc import ZeroMqQueue
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        reset_worker_wire_state,
        worker_decode_raw_frame,
        worker_publish_responses,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        _build_native_perf_metrics,
        _timing_dict_to_event_metrics,
        proxy_decode_raw_frame,
        proxy_send_request,
        reset_proxy_wire_state,
    )
    from tensorrt_llm.metrics.enums import RequestEventTiming
    from tensorrt_llm.sampling_params import SamplingParams

    # 1. ZeroMqQueue must reject use_hmac_encryption=False in __init__, and a bypassed
    #    unencrypted strict instance must still reject _recv_data() with StrictProtoWireError.
    with pytest.raises(RuntimeError):
        ZeroMqQueue(
            address=None,
            is_server=True,
            use_hmac_encryption=False,
            serve_engine_wire_enabled=True,
            serve_engine_wire_strict=True,
        )
    bypassed_q = object.__new__(ZeroMqQueue)
    bypassed_q.socket = None
    bypassed_q.context = None
    bypassed_q.socket_type = 0
    bypassed_q.use_hmac_encryption = False
    bypassed_q._serve_engine_wire_strict = True
    with pytest.raises(StrictProtoWireError):
        bypassed_q._recv_data()

    # 2. Real nanobind KvCacheTransferMode enum encodes cleanly in strict mode.
    ret_cfg = tllm.KvCacheRetentionConfig(
        token_range_retention_configs=[],
        decode_retention_priority=50,
        transfer_mode=tllm.KvCacheTransferMode.DRAM,
    )
    req_kv = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4),
        kv_cache_retention_config=ret_cfg,
    ).set_id(701)
    rebuilt_kv = _send_real_request(req_kv, mode="strict")
    assert rebuilt_kv.kv_cache_retention_config is not None
    assert rebuilt_kv.kv_cache_retention_config.transfer_mode == tllm.KvCacheTransferMode.DRAM

    # 3. explicit strict=True overrides env var in worker_decode_raw_frame.
    monkeypatch.setenv("TLLM_SERVE_ENGINE_ZMQ", "auto")
    key = os.urandom(32)
    bad_kv_req = pb.request_pb2.Request(handle=702, request_id="bad-kv", prompt_tokens=[1, 2])
    bad_kv_req.stop.max_tokens = 4
    bad_kv_req.kv.hints.protocol_version = "0.1"
    bad_kv_req.kv.hints.message_id = "m"
    bad_kv_req.kv.hints.extra_fields = b"[1, 2]"
    cmsg_kv = pb.session_pb2.ClientMessage(
        submit_batch=pb.session_pb2.SubmitBatch(requests=[bad_kv_req])
    )
    raw_kv = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cmsg_kv.SerializeToString(), key)
    (out_strict,) = worker_decode_raw_frame(raw_kv, key, strict=True)
    assert isinstance(out_strict, ErrorResponse) and out_strict.client_id == 702

    # 4. logprobs=0 + logprobs_simple_format=True roundtrips to worker SamplingParams.
    req_simple = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4, logprobs=0, logprobs_simple_format=True),
    ).set_id(703)
    rebuilt_simple = _send_real_request(req_simple, mode="strict")
    assert rebuilt_simple.sampling_params.logprobs == 0
    assert rebuilt_simple.sampling_params.logprobs_simple_format is True

    # 5. Unreached timing milestones stay 0 / timedelta(0) instead of fabricating arrival_time,
    #    and host_accept_ns-only timing does not fabricate RequestPerfMetrics when disabled.
    unreached = {
        "host_accept_ns": 100_000_000_000,
        "first_scheduled_us": 0,
        "first_token_us": 0,
        "last_token_us": 0,
    }
    ev = _timing_dict_to_event_metrics(unreached)
    assert ev[RequestEventTiming.ARRIVAL_TIME] == pytest.approx(100.0)
    assert ev[RequestEventTiming.FIRST_SCHEDULED_TIME] == 0.0
    assert ev[RequestEventTiming.FIRST_TOKEN_TIME] == 0.0
    assert ev[RequestEventTiming.LAST_TOKEN_TIME] == 0.0
    rpm = _build_native_perf_metrics(unreached)
    assert rpm.timing_metrics.arrival_time == datetime.timedelta(seconds=100.0)
    assert rpm.timing_metrics.first_scheduled_time == datetime.timedelta(0)
    assert rpm.timing_metrics.first_token_time == datetime.timedelta(0)
    assert rpm.timing_metrics.last_token_time == datetime.timedelta(0)

    anchor_only_rsp = ZmqStepResponse(
        client_id=704,
        request_id=704,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[5]],
            finish_reasons=[ZmqFinishReason.END_ID],
            request_perf_metrics=unreached,
        ),
    )
    anchor_smsg = encode_step_responses([anchor_only_rsp], frame_seq=1)
    anchor_raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, anchor_smsg.SerializeToString(), key)
    (decoded_anchor,) = proxy_decode_raw_frame(
        anchor_raw,
        key,
        results_map={
            704: types.SimpleNamespace(
                sampling_params=SamplingParams(max_tokens=4, return_perf_metrics=False)
            )
        },
    )
    assert isinstance(decoded_anchor, ZmqStepResponse)
    assert decoded_anchor.result.request_perf_metrics is None

    # 6. Response SHM segment is unlinked if encoding fails on a subsequent row in the same frame.
    import pathlib

    from google.protobuf.message import Message as ProtoMessage

    from tensorrt_llm.executor.zmq_wire.codec import encode_step_responses_bytes

    created_shm: list[pathlib.Path] = []
    orig_write = wc.write_shm_bytes

    def _recording_write(data: bytes) -> ProtoMessage:
        loc = orig_write(data)
        created_shm.append(wc._shm_path_for_name(loc.name))
        return loc

    monkeypatch.setattr(wc, "write_shm_bytes", _recording_write)
    big_logits = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 4096),
        data=b"\x00" * (4096 * 4),
    )
    row_ok = ZmqStepResponse(
        client_id=705,
        request_id=705,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[1]],
            finish_reasons=[ZmqFinishReason.END_ID],
            generation_logits=big_logits,
        ),
    )
    row_bad = ZmqStepResponse(
        client_id=706,
        request_id=706,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[1, 2, 3]],
            log_probs=[[1.0]],  # length mismatch (1 != 3 and not 3-1) -> ValueError
        ),
    )
    with pytest.raises(ValueError):
        encode_step_responses_bytes([row_ok, row_bad], frame_seq=1, max_inline_bytes=0)
    assert created_shm and all(not p.exists() for p in created_shm)

    # 7. reset_proxy_wire_state / reset_worker_wire_state clear session seq counters cleanly.
    reset_proxy_wire_state(0)
    reset_worker_wire_state()
    cap_q = _CapQueue(key)
    assert proxy_send_request(
        cap_q,
        GenerationRequest([1, 2], sampling_params=SamplingParams(max_tokens=2)).set_id(707),
        mode="strict",
        frontend_id=0,
    )
    _, _, payload = unpack_raw_frame(cap_q.sent[-1], key)
    cmsg_check = pb.session_pb2.ClientMessage()
    cmsg_check.ParseFromString(payload)
    assert cmsg_check.submit_batch.consumed_frame_seq == 0

    # 8. worker_publish_responses defers _pop_result until send succeeds.
    popped_ids: list[int] = []

    class _FailingQueue:
        hmac_key = key

        def send_raw(self, _data: bytes) -> None:
            raise RuntimeError("send failed")

    failing_w = types.SimpleNamespace(
        frontend_result_queues=None,
        result_queue=_FailingQueue(),
        _refused_client_ids=set(),
        _has_background_error=lambda: False,
        _pop_result=popped_ids.append,
        _results={},
    )
    with pytest.raises(RuntimeError, match="send failed"):
        worker_publish_responses(
            failing_w,
            [
                ZmqStepResponse(
                    client_id=708,
                    request_id=708,
                    result=ZmqStepResult(
                        is_final=True,
                        is_request_done=True,
                        output_token_ids=[[5]],
                        finish_reasons=[ZmqFinishReason.END_ID],
                    ),
                )
            ],
            mode="strict",
        )
    assert popped_ids == []


def test_r2_review_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for R2 review fixes (#1, #2, #7, #8, #10, #11, #13, #14)."""
    import inspect
    import queue as _queue

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor import worker as worker_mod
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
        worker_decode_raw_frame,
        worker_publish_responses,
    )
    from tensorrt_llm.inputs.multimodal import MultimodalInput, MultimodalParams
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        proxy_decode_raw_frame,
        proxy_send_request,
    )
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)

    # R2 #1: worker_publish_responses re-checks _has_background_error() per response so a
    # single queued background error does not raise queue.Empty on the 2nd response.
    err_q: _queue.Queue[Exception] = _queue.Queue()
    err_q.put(RuntimeError("bg failure"))
    cap_bg = _CapQueue(key)
    monkeypatch.setattr(base_worker, "_maybe_wrap_response", lambda _worker, r: r)

    def _create_err(rsp: ZmqStepResponse) -> ErrorResponse:
        bck_err = err_q.get_nowait()
        return ErrorResponse(rsp.client_id, str(bck_err), rsp.request_id)

    bg_worker = _fake_worker(
        result_queue=cap_bg,
        _has_background_error=lambda: not err_q.empty(),
        _create_error_response=_create_err,
    )
    rsp_bg_1 = ZmqStepResponse(
        client_id=801,
        request_id=801,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[11]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
        ),
    )
    rsp_bg_2 = ZmqStepResponse(
        client_id=802,
        request_id=802,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[22]],
            finish_reasons=[ZmqFinishReason.END_ID],
        ),
    )
    assert worker_publish_responses(bg_worker, [rsp_bg_1, rsp_bg_2], mode="strict") is True
    assert len(cap_bg.sent) == 1
    decoded_bg = proxy_decode_raw_frame(cap_bg.sent[0], key)
    assert decoded_bg is not None and len(decoded_bg) == 2
    assert isinstance(decoded_bg[0], ErrorResponse) and decoded_bg[0].client_id == 801
    assert isinstance(decoded_bg[1], ZmqStepResponse) and decoded_bg[1].client_id == 802

    # R2 #2: worker_main calls worker.start() before queueing an ErrorResponse from wire decode,
    # ensuring the response thread drains it even when it is the very first request.
    worker_main_src = inspect.getsource(worker_mod.worker_main)
    err_branch_idx = worker_main_src.index("elif isinstance(req, ErrorResponse):")
    gen_branch_idx = worker_main_src.index("elif isinstance(req, GenerationRequest):")
    err_branch_src = worker_main_src[err_branch_idx:gen_branch_idx]
    assert "worker.start()" in err_branch_src
    assert err_branch_src.index("worker.start()") < err_branch_src.index("temp_error_responses.put")

    # Variable and fixed single-beam requests both retain the explicit beam flag.
    req_bwa = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(
            max_tokens=4, use_beam_search=True, best_of=1, beam_width_array=[1, 2]
        ),
    ).set_id(803)
    rebuilt_bwa = _send_real_request(req_bwa, mode="strict")
    assert isinstance(rebuilt_bwa, GenerationRequest)
    assert rebuilt_bwa.sampling_params.use_beam_search is True
    assert rebuilt_bwa.sampling_params.beam_width_array == [1, 2]

    reset_global_wire_stats()
    req_beam1 = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4, use_beam_search=True, best_of=1),
    ).set_id(804)
    rebuilt_beam1 = _send_real_request(req_beam1, mode="strict")
    assert isinstance(rebuilt_beam1, GenerationRequest)
    assert rebuilt_beam1.sampling_params.use_beam_search is True
    assert rebuilt_beam1.sampling_params.best_of == 1
    assert get_global_wire_stats()["pickle_fallbacks"] == 0
    reset_global_wire_stats()

    # R2 #8: malformed KvHintsSnapshot fails as ErrorResponse even in auto mode (not dropped).
    monkeypatch.setenv("TLLM_SERVE_ENGINE_ZMQ", "auto")
    bad_hints_req = pb.request_pb2.Request(
        handle=805, request_id="bad-kv-hints-auto", prompt_tokens=[1, 2]
    )
    bad_hints_req.stop.max_tokens = 4
    bad_hints_req.kv.hints.protocol_version = "0.1"
    bad_hints_req.kv.hints.message_id = "m-auto"
    bad_hints_req.kv.hints.extra_fields = b"[1, 2]"
    cmsg_hints = pb.session_pb2.ClientMessage(
        submit_batch=pb.session_pb2.SubmitBatch(requests=[bad_hints_req])
    )
    raw_hints = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cmsg_hints.SerializeToString(), key)
    (out_auto_hints,) = worker_decode_raw_frame(raw_hints, key, strict=False)
    assert isinstance(out_auto_hints, ErrorResponse) and out_auto_hints.client_id == 805

    # R2 #10: multi-beam frame where beam 0 has cum_log_probs=None/log_probs=None and beam 1
    # has values keeps cum_log_probs and log_probs 1-to-1 aligned with output_token_ids (idx 0
    # == None), and logprobs_simple_format=True preserves None entries without crashing.
    beam_frame = encode_step_responses(
        [
            ZmqStepResponse(
                client_id=806,
                request_id=806,
                result=ZmqStepResult(
                    sequence_index=0,
                    output_token_ids=[[10]],
                    cum_log_probs=None,
                    log_probs=None,
                    finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                    replace_from=0,
                    is_final=False,
                    is_request_done=False,
                ),
            ),
            ZmqStepResponse(
                client_id=806,
                request_id=806,
                result=ZmqStepResult(
                    sequence_index=1,
                    output_token_ids=[[20]],
                    cum_log_probs=[-0.5],
                    log_probs=[[{20: ZmqLogprob(logprob=-0.5, rank=1)}]],
                    finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                    replace_from=0,
                    is_final=False,
                    is_request_done=False,
                ),
            ),
        ],
        frame_seq=1,
    )
    raw_beam = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, beam_frame.SerializeToString(), key)
    beam_results_map = {
        806: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=True,
                logprobs_simple_format=True,
            )
        )
    }
    (decoded_beam,) = proxy_decode_raw_frame(raw_beam, key, results_map=beam_results_map)
    assert isinstance(decoded_beam, ZmqStepResponse)
    assert decoded_beam.result is not None
    assert decoded_beam.result.output_token_ids == [[10], [20]]
    assert decoded_beam.result.cum_log_probs is not None
    assert len(decoded_beam.result.cum_log_probs) == 2
    assert decoded_beam.result.cum_log_probs[0] is None
    assert decoded_beam.result.cum_log_probs[1] == pytest.approx(-0.5)
    assert decoded_beam.result.log_probs is not None
    assert len(decoded_beam.result.log_probs) == 2
    assert decoded_beam.result.log_probs[0] is None
    assert decoded_beam.result.log_probs[1] == [pytest.approx(-0.5)]

    # R2 #11: ZmqStepResult carries ctx_computed_tokens / ctx_first_begin / ctx_num_chunks
    # through encode/decode when protobuf defines ContextChunkStats, and GenerationResult
    # preserves them across intermediate streaming steps.
    if hasattr(pb.output_pb2, "ContextChunkStats"):
        step1_ctx = ZmqStepResponse(
            client_id=807,
            request_id=807,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                output_token_ids=[[41]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                row_flags=wc.ROW_FLAG_FIRST_ROW,
                ctx_computed_tokens=128,
                ctx_first_begin=0,
                ctx_num_chunks=2,
            ),
        )
        step2_mid = ZmqStepResponse(
            client_id=807,
            request_id=807,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                output_token_ids=[[42]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            ),
        )
        step3_final = ZmqStepResponse(
            client_id=807,
            request_id=807,
            result=ZmqStepResult(
                is_final=True,
                is_request_done=True,
                output_token_ids=[[43]],
                finish_reasons=[ZmqFinishReason.END_ID],
                ctx_computed_tokens=128,
                ctx_first_begin=0,
                ctx_num_chunks=2,
            ),
        )
        dec_step1 = decode_step_frame(encode_step_responses([step1_ctx], frame_seq=1))[0]
        assert dec_step1.result is not None
        assert dec_step1.result.ctx_computed_tokens == 128
        assert dec_step1.result.ctx_first_begin == 0
        assert dec_step1.result.ctx_num_chunks == 2

        dec_step2 = decode_step_frame(encode_step_responses([step2_mid], frame_seq=2))[0]
        dec_step3 = decode_step_frame(encode_step_responses([step3_final], frame_seq=3))[0]
        assert dec_step3.result is not None
        assert dec_step3.result.ctx_computed_tokens == 128
        assert dec_step3.result.ctx_first_begin == 0
        assert dec_step3.result.ctx_num_chunks == 2

        gen_req_ctx = GenerationRequest(
            [1, 2, 3], sampling_params=SamplingParams(max_tokens=4), streaming=True
        ).set_id(807)
        gen_res_ctx = GenerationResult(gen_req_ctx)
        gen_res_ctx._handle_response(dec_step1)
        assert gen_res_ctx.ctx_computed_tokens == 128
        assert gen_res_ctx.ctx_first_begin == 0
        assert gen_res_ctx.ctx_num_chunks == 2
        gen_res_ctx._handle_response(dec_step2)
        assert gen_res_ctx.ctx_computed_tokens == 128
        assert gen_res_ctx.ctx_first_begin == 0
        assert gen_res_ctx.ctx_num_chunks == 2
        gen_res_ctx._handle_response(dec_step3)
        assert gen_res_ctx.ctx_computed_tokens == 128
        assert gen_res_ctx.ctx_first_begin == 0
        assert gen_res_ctx.ctx_num_chunks == 2

    # R2 #13: struct.error during multimodal hash packing falls back to pickle in auto mode
    # and raises StrictProtoWireError in strict mode.
    reset_global_wire_stats()
    bad_mm_input = MultimodalInput.from_components(
        [[1 << 40]],  # overflows 32-bit signed int in struct.pack('<1i', ...)
        [0],
        [4],
    )
    req_bad_hash = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4),
        multimodal_params=MultimodalParams(multimodal_input=bad_mm_input),
    ).set_id(808)
    cap_struct = _CapQueue(key)
    assert proxy_send_request(cap_struct, req_bad_hash, mode="auto") is False
    assert cap_struct.sent == []
    assert get_global_wire_stats()["pickle_fallbacks"] == 1
    with pytest.raises(StrictProtoWireError):
        proxy_send_request(cap_struct, req_bad_hash, mode="strict")
    reset_global_wire_stats()

    # R2 #14: request with scheduling_params=None roundtrips with rebuilt.scheduling_params is None.
    req_no_sched = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4),
        scheduling_params=None,
    ).set_id(809)
    rebuilt_no_sched = _send_real_request(req_no_sched, mode="strict")
    assert isinstance(rebuilt_no_sched, GenerationRequest)
    assert rebuilt_no_sched.scheduling_params is None

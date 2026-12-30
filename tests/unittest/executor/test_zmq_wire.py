# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU unit tests for trtllm.engine.v1 (v1.1) over ZeroMQ.

Covers:
  - Transport layer: binary HMAC frame format (magic=0x53), constant-time verification,
    tamper/wrong-key/truncation rejection, strict zero-pickle mode (StrictProtoWireError),
    TLLM_ENGINE_PROTO_MODE env modes (0/off/auto/strict), InMemoryZmqQueue + optional real pyzmq.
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
import sys
import types
from pathlib import Path
from typing import Optional, Sequence

import pytest

__extra_import_path__ = ["."]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _zmq_wire_test_helpers import (  # noqa: E402
    InMemoryZmqQueue,
    LocalBlobStore,
    ZmqRawSocketWrapper,
    require_row_extra,
    require_step_result,
)

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.executor.utils import FRONTEND_ID_SHIFT
from tensorrt_llm.executor.zmq_wire import (
    FRAME_MAGIC,
    ChannelTag,
    FrameAuthError,
    FrameFormatError,
    RawTensor,
    StrictProtoWireError,
    UnsupportedCallableError,
    ZmqFinishReason,
    ZmqLogprob,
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
    monkeypatch.delenv("TLLM_ENGINE_PROTO_MODE", raising=False)
    assert get_zmq_wire_mode() == "off"
    for val, expected in [
        ("", "off"),
        ("0", "off"),
        ("off", "off"),
        ("auto", "auto"),
        ("1", "auto"),
        ("strict", "strict"),
        ("STRICT", "strict"),
    ]:
        monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", val)
        assert get_zmq_wire_mode() == expected
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "bogus")
    with pytest.raises(ValueError, match="TLLM_ENGINE_PROTO_MODE"):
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
        expected_loc = {
            pb.common_pb2.TENSOR_DELIVERY_INLINE: "inline_bytes",
            pb.common_pb2.TENSOR_DELIVERY_SHM: "shm",
            pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH: "blob",
        }[delivery_mode]
        matches = [
            mi
            for mi in cmsg_p.submit_batch.requests[0].mm.model_inputs
            if mi.path == "image.pixel_values"
        ]
        assert len(matches) == 1
        assert matches[0].tensor.WhichOneof("location") == expected_loc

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


def test_zmq_security_and_protocol_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HMAC auth, strict pickle blocking, blob isolation, non-beam n>1, profile control, and lane clamping."""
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

    # ZeroMqQueue._parse_data verifies HMAC before returning a raw 0x53 frame,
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

    # Strict queue must reject pickled payloads before calling pickle.loads.
    from tensorrt_llm.executor import ipc as ipc_mod

    def _fail_pickle(_data: bytes) -> object:
        pytest.fail("pickle.loads must not be called on strict queue")

    pickled_body = pickle.dumps({"evil": True})
    pickled_sig = hmac.new(key, pickled_body, hashlib.sha256).digest()
    with monkeypatch.context() as mp:
        mp.setattr(ipc_mod.pickle, "loads", _fail_pickle)
        with pytest.raises(StrictProtoWireError):
            q_opt._parse_data(pickled_body + pickled_sig)
        assert q_opt._parse_data(payload + good_sig) == RawServeEngineFrame(payload + good_sig)

    # LocalBlobStore enforces session ownership (no session_id=0 wildcard), randomizes blob_id,
    # and rejects negative slice bounds.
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

    # Non-beam n > 1 responses stay separate in proxy_decode_raw_frame and set is_final only on request_done.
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
    assert [require_step_result(r).sequence_index for r in decoded_n2] == [0, 1]
    assert require_step_result(decoded_n2[0]).is_final is False
    assert require_step_result(decoded_n2[1]).is_final is False

    # StartProfileRequest / StopProfileRequest round-trip in strict mode.
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")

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

    # Multi-frontend worker_publish_responses clamps out-of-range frontend_id without IndexError.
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
    """LlmResult._result bytes must be deserialized before reading finish_reasons."""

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

    req = _real_generation_request()
    assert proxy_send_request(q, req, mode="auto")
    assert req._wire_generated_only
    no_hmac_q = types.SimpleNamespace(hmac_key=None)
    assert proxy_send_request(no_hmac_q, req, mode="auto") is False
    assert not req._wire_generated_only
    assert get_global_wire_stats()["pickle_fallbacks"] == 1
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
        proxy_res.queue.setup_lazily()
        assert worker_req.socket is not None and proxy_res.queue.socket is not None
        assert _pyzmq is not None
        worker_req.socket.setsockopt(_pyzmq.RCVTIMEO, 5000)
        proxy_res.queue.socket.setsockopt(_pyzmq.RCVTIMEO, 5000)

        def _recv_bounded(label: str, fn: object) -> object:
            try:
                assert callable(fn)
                return fn()
            except _pyzmq.Again as exc:
                raise AssertionError(f"Timed out waiting for {label}") from exc

        assert proxy_send_request(proxy_req, _real_generation_request(client_id=77), mode=mode)
        send_shutdown_sentinel(proxy_req)
        received = _recv_bounded(
            "request or request shutdown sentinel",
            lambda: list(_incoming_requests(worker_req, serve_engine_wire_mode=mode)),
        )
        assert isinstance(received, list)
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

        frame = _recv_bounded("result frame", proxy_res.get)
        assert isinstance(frame, RawServeEngineFrame)
        decoded = proxy_decode_raw_frame(frame.data, proxy_res.queue.hmac_key)
        assert decoded is not None and len(decoded) == 1
        assert decoded[0].client_id == 77
        assert require_step_result(decoded[0]).output_token_ids == [[8, 9]]
        assert require_step_result(decoded[0]).is_final is True
        sentinel = _recv_bounded("result shutdown sentinel", proxy_res.get)
        assert isinstance(sentinel, RawServeEngineFrame)
        assert proxy_decode_raw_frame(sentinel.data, proxy_res.queue.hmac_key) is None

        if mode == "strict":
            # A pickled message on a strict queue is rejected before pickle.loads.
            worker_res.put(["pickled"])
            with pytest.raises(StrictProtoWireError):
                _recv_bounded("strict pickled rejection frame", proxy_res.get)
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

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    helper = AwaitResponseHelper(types.SimpleNamespace(enable_postprocess_parallel=False))
    # RPC / Ray workers never get the ZeroMQ IPC result queues, so the wire stays off.
    assert helper.serve_engine_wire_mode == "off"


def _uncarried_cases() -> list[object]:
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
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_publish_responses
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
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


@pytest.mark.parametrize(
    ("max_seq_len", "extra_sp_kwargs", "reject_match"),
    [
        (None, {}, None),
        (4, {}, None),
        (None, {"return_generation_logits": True}, "return_generation_logits"),
        (None, {"return_routed_experts": True}, "token-aligned generation outputs"),
        (None, {"additional_model_outputs": ["hidden_gen"]}, "token-aligned generation outputs"),
        (None, {"guided_decoding": {"json_object": True}}, "guided_decoding"),
    ],
)
def test_strict_proxy_continues_builtin_thinking_budget_without_pickle(
    max_seq_len: int | None,
    extra_sp_kwargs: dict[str, object],
    reject_match: str | None,
) -> None:
    import threading
    from queue import Queue

    from tensorrt_llm.bindings.executor import FinishReason
    from tensorrt_llm.executor.request import CancellingRequest, GenerationRequest
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
    from tensorrt_llm.llmapi.thinking_budget import (
        ThinkingBudgetLogitsProcessor as BuiltinThinkingBudgetLogitsProcessor,
    )
    from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams

    resolved_sp_kwargs = dict(extra_sp_kwargs)
    if isinstance(resolved_sp_kwargs.get("guided_decoding"), dict):
        resolved_sp_kwargs["guided_decoding"] = GuidedDecodingParams(
            **resolved_sp_kwargs["guided_decoding"]
        )

    class _Proxy:
        _serve_engine_wire_mode = "strict"
        _prompt_tail = None
        _engine_dead = False
        _fatal_error = None
        doing_shutdown = False
        _frontend_id = 0
        _wire_session_key = object()
        _wire_decode_logged_handles = None
        submit = GenerationExecutorProxy.submit
        dispatch_result_task = GenerationExecutorProxy.dispatch_result_task
        _get_admission_lock = GenerationExecutorProxy._get_admission_lock
        _fail_results_once = GenerationExecutorProxy._fail_results_once
        _retire_postprocessed_result = GenerationExecutorProxy._retire_postprocessed_result

        def __init__(self) -> None:
            self._engine_max_seq_len = max_seq_len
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
    request = GenerationRequest(
        [1, 28],
        sampling_params=SamplingParams(
            end_id=2,
            max_tokens=5,
            logits_processor=BuiltinThinkingBudgetLogitsProcessor(1, [28], [30, 31]),
            **resolved_sp_kwargs,
        ),
    )
    if reject_match is not None:
        with pytest.raises(StrictProtoWireError, match=reject_match):
            proxy.submit(request)
        assert not proxy.requests and not proxy._results
        return
    result = proxy.submit(request)
    (phase_one,) = proxy.requests
    assert phase_one.streaming and phase_one.sampling_params.logits_processor is None
    proxy.respond(101, [10, 12], FinishReason.NOT_FINISHED)
    assert len(proxy.requests) == 2
    assert proxy.requests[1].id == 101
    proxy.respond(101, [12], FinishReason.CANCELLED)
    if max_seq_len is not None:
        assert len(proxy.requests) == 2
        assert result.result(timeout=2).outputs[0].token_ids == [10, 30]
        assert result.outputs[0].finish_reason == "length"
        assert not proxy._results and not proxy._thinking_requests
        return
    phase_two = proxy.requests[2]
    assert phase_two.id == 102
    assert phase_two.prompt_token_ids == [1, 28, 10, 30, 31]
    assert phase_two.sampling_params.max_tokens == 2
    proxy.respond(102, [20], FinishReason.END_ID)
    result.result()
    assert result.request_id == 101
    assert result.outputs[0].token_ids == [10, 30, 31, 20]
    assert not proxy._results and not proxy._thinking_requests


@pytest.mark.parametrize("include_stop", [False, True])
def test_strict_proxy_thinking_budget_honors_synthesized_stop_tokens(
    include_stop: bool,
) -> None:
    import threading
    from queue import Queue

    from tensorrt_llm.bindings.executor import FinishReason
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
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
        _frontend_id = 0
        _wire_session_key = object()
        _wire_decode_logged_handles = None
        submit = GenerationExecutorProxy.submit
        dispatch_result_task = GenerationExecutorProxy.dispatch_result_task
        _get_admission_lock = GenerationExecutorProxy._get_admission_lock
        _fail_results_once = GenerationExecutorProxy._fail_results_once
        _retire_postprocessed_result = GenerationExecutorProxy._retire_postprocessed_result

        def __init__(self) -> None:
            self._engine_max_seq_len = None
            self._get_next_client_id = iter(range(201, 220)).__next__
            self._results = {}
            self._thinking_requests = {}
            self._thinking_lock = threading.Lock()
            self.result_queue = Queue()
            self.requests = []

        def _send_request(self, request: object) -> None:
            worker_request = _send_real_request(request, mode="strict")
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
    # 1. Synthesized closing token 12 matches stop_token_ids=[12] -> stop immediately,
    # honor include_stop_str_in_output, and submit zero phase-two requests.
    req = GenerationRequest(
        [1, 28],
        sampling_params=SamplingParams(
            end_id=2,
            max_tokens=5,
            stop_token_ids=[12],
            include_stop_str_in_output=include_stop,
            logits_processor=BuiltinThinkingBudgetLogitsProcessor(1, [28], [12, 13]),
        ),
        disaggregated_params=DisaggregatedParams(request_type="context_and_generation"),
    )
    res = proxy.submit(req)
    proxy.respond(201, [11, 99], FinishReason.NOT_FINISHED)
    assert len(proxy.requests) == 2 and isinstance(proxy.requests[1], CancellingRequest)
    proxy.respond(201, [99], FinishReason.CANCELLED)
    # Zero phase-two submissions (only phase-1 submit + cancel).
    assert len(proxy.requests) == 2
    done = res.result(timeout=2)
    assert done.outputs[0].finish_reason == "stop"
    assert done.outputs[0].stop_reason == 12
    assert done.outputs[0].token_ids == ([11, 12] if include_stop else [11])
    assert not proxy._results and not proxy._thinking_requests

    if not include_stop:
        # 2. prompt_ignore_length > original prompt length clamps to original prompt length on
        # phase-two continuation; non-empty handoff DisaggregatedParams is still rejected.
        with pytest.raises(StrictProtoWireError, match="disaggregated handoff state"):
            proxy.submit(
                GenerationRequest(
                    [1, 28],
                    sampling_params=SamplingParams(
                        end_id=2,
                        max_tokens=5,
                        logits_processor=BuiltinThinkingBudgetLogitsProcessor(1, [28], [30]),
                    ),
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_and_generation", ctx_request_id=7
                    ),
                )
            )
        prompt = [1, 2, 3, 28]
        p_req = GenerationRequest(
            prompt,
            sampling_params=SamplingParams(
                end_id=2,
                max_tokens=5,
                frequency_penalty=0.5,
                prompt_ignore_length=100,
                logits_processor=BuiltinThinkingBudgetLogitsProcessor(1, [28], [30]),
            ),
            disaggregated_params=DisaggregatedParams(request_type="context_and_generation"),
        )
        p_res = proxy.submit(p_req)
        proxy.respond(p_req.id, [10, 12], FinishReason.NOT_FINISHED)
        proxy.respond(p_req.id, [12], FinishReason.CANCELLED)
        phase_two = proxy.requests[-1]
        assert isinstance(phase_two, GenerationRequest)
        assert phase_two.prompt_token_ids == [*prompt, 10, 30]
        assert phase_two.sampling_params.prompt_ignore_length == len(prompt)
        proxy.respond(phase_two.id, [20], FinishReason.END_ID)
        assert p_res.result(timeout=2).outputs[0].token_ids == [10, 30, 20]

        # 3. LENGTH outranks STOP_WORDS at exact max_tokens boundary (token 12 preserved),
        # and min_tokens suppresses single-token stops before the floor.
        len_req = GenerationRequest(
            [1, 28],
            sampling_params=SamplingParams(
                end_id=2,
                max_tokens=2,
                stop_token_ids=[12],
                include_stop_str_in_output=False,
                logits_processor=BuiltinThinkingBudgetLogitsProcessor(1, [28], [12, 13]),
            ),
        )
        len_res = proxy.submit(len_req)
        proxy.respond(len_req.id, [11, 99], FinishReason.NOT_FINISHED)
        proxy.respond(len_req.id, [99], FinishReason.CANCELLED)
        len_done = len_res.result(timeout=2)
        assert len_done.outputs[0].finish_reason == "length"
        assert len_done.outputs[0].token_ids == [11, 12]

        min_req = GenerationRequest(
            [1, 28],
            sampling_params=SamplingParams(
                end_id=2,
                max_tokens=5,
                min_tokens=4,
                stop_token_ids=[12],
                logits_processor=BuiltinThinkingBudgetLogitsProcessor(1, [28], [12, 13]),
            ),
        )
        min_res = proxy.submit(min_req)
        proxy.respond(min_req.id, [11, 99], FinishReason.NOT_FINISHED)
        proxy.respond(min_req.id, [99], FinishReason.CANCELLED)
        min_phase_two = proxy.requests[-1]
        assert isinstance(min_phase_two, GenerationRequest)
        assert min_phase_two.prompt_token_ids == [1, 28, 11, 12, 13]
        assert min_phase_two.sampling_params.min_tokens == 1
        proxy.respond(min_phase_two.id, [20], FinishReason.NOT_FINISHED)
        proxy.respond(min_phase_two.id, [2], FinishReason.END_ID)
        assert min_res.result(timeout=2).outputs[0].token_ids == [11, 12, 13, 20, 2]

        # 4. Synthesized EOS (end_id=2) stops immediately with zero phase-two submissions.
        eos_req = GenerationRequest(
            [1, 28],
            sampling_params=SamplingParams(
                end_id=2,
                max_tokens=5,
                logits_processor=BuiltinThinkingBudgetLogitsProcessor(1, [28], [2, 13]),
            ),
        )
        eos_res = proxy.submit(eos_req)
        before_eos = len(proxy.requests)
        proxy.respond(eos_req.id, [11, 99], FinishReason.NOT_FINISHED)
        proxy.respond(eos_req.id, [99], FinishReason.CANCELLED)
        assert len(proxy.requests) == before_eos + 1  # cancel only, no phase 2
        eos_done = eos_res.result(timeout=2)
        assert eos_done.outputs[0].finish_reason == "stop"
        assert eos_done.outputs[0].token_ids == [11, 2]

        # 5. ignore_eos=True disables synthesized stop sequences just like the worker.
        ig_req = GenerationRequest(
            [1, 28],
            sampling_params=SamplingParams(
                end_id=2,
                max_tokens=5,
                ignore_eos=True,
                stop_token_ids=[12],
                logits_processor=BuiltinThinkingBudgetLogitsProcessor(1, [28], [12, 13]),
            ),
        )
        ig_res = proxy.submit(ig_req)
        proxy.respond(ig_req.id, [11, 99], FinishReason.NOT_FINISHED)
        proxy.respond(ig_req.id, [99], FinishReason.CANCELLED)
        ig_phase_two = proxy.requests[-1]
        assert isinstance(ig_phase_two, GenerationRequest)
        assert ig_phase_two.prompt_token_ids == [1, 28, 11, 12, 13]
        proxy.respond(ig_phase_two.id, [20, 21], FinishReason.LENGTH)
        assert ig_res.result(timeout=2).outputs[0].token_ids == [11, 12, 13, 20, 21]

        # 6. Below min_tokens, single-token stop_token_ids=[12] is skipped while multi-token
        # stop [11, 12] still triggers and trims both tokens.
        mt_sp = SamplingParams(
            end_id=2,
            max_tokens=5,
            min_tokens=4,
            stop_token_ids=[12],
            include_stop_str_in_output=False,
            logits_processor=BuiltinThinkingBudgetLogitsProcessor(1, [28], [12, 13]),
        )
        mt_sp._stop_word_ids = [[11, 12]]
        mt_sp.stop = ["pair_stop"]
        mt_req = GenerationRequest([1, 28], sampling_params=mt_sp)
        mt_res = proxy.submit(mt_req)
        before_mt = len(proxy.requests)
        proxy.respond(mt_req.id, [11, 99], FinishReason.NOT_FINISHED)
        proxy.respond(mt_req.id, [99], FinishReason.CANCELLED)
        assert len(proxy.requests) == before_mt + 1  # cancel only, no phase 2
        mt_done = mt_res.result(timeout=2)
        assert mt_done.outputs[0].finish_reason == "stop"
        assert mt_done.outputs[0].stop_reason == "pair_stop"
        assert mt_done.outputs[0].token_ids == []

        # 7. Multi-token stop sequence spanning prompt boundary matches on synthesized token
        # for both include_stop_str_in_output=False and True.
        for span_include_stop in (False, True):
            span_sp = SamplingParams(
                end_id=2,
                max_tokens=5,
                include_stop_str_in_output=span_include_stop,
                logits_processor=BuiltinThinkingBudgetLogitsProcessor(0, [28], [12, 13]),
            )
            span_sp._stop_word_ids = [[28, 12]]
            span_sp.stop = ["prompt_span"]
            span_req = GenerationRequest([1, 28], sampling_params=span_sp)
            span_res = proxy.submit(span_req)
            before_count = len(proxy.requests)
            proxy.respond(span_req.id, [99], FinishReason.NOT_FINISHED)
            proxy.respond(span_req.id, [99], FinishReason.CANCELLED)
            assert len(proxy.requests) == before_count + 1  # only cancel, no phase 2
            span_done = span_res.result(timeout=2)
            assert span_done.outputs[0].finish_reason == "stop"
            assert span_done.outputs[0].stop_reason == "prompt_span"
            assert span_done.outputs[0].token_ids == ([12] if span_include_stop else [])


@pytest.mark.parametrize(
    ("counts_whole", "worker_effective_max", "expect_truncated"),
    [
        (False, None, False),  # Helix + KVCacheManagerV1: int(8/2)=4, avail=6, max_tokens=5
        (True, None, True),  # Helix + KVCacheManagerV2: whole seq 8, avail=2, truncates tag
        (False, 2, True),  # Worker-reported effective_max_tokens=2 overrides fallback (auto->V2)
        (True, 6, False),  # Worker-reported effective_max_tokens=6 overrides stale cap & Phase 2
    ],
)
def test_strict_proxy_thinking_budget_cp_max_seq_len_parity(
    counts_whole: bool,
    worker_effective_max: int | None,
    expect_truncated: bool,
) -> None:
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
        _frontend_id = 0
        _wire_session_key = object()
        _wire_decode_logged_handles = None
        _engine_max_seq_len = 10
        _engine_cp_size = 2
        _engine_max_seq_len_counts_whole_sequence = counts_whole
        submit = GenerationExecutorProxy.submit
        dispatch_result_task = GenerationExecutorProxy.dispatch_result_task
        _get_admission_lock = GenerationExecutorProxy._get_admission_lock
        _fail_results_once = GenerationExecutorProxy._fail_results_once
        _retire_postprocessed_result = GenerationExecutorProxy._retire_postprocessed_result

        def __init__(self) -> None:
            self._get_next_client_id = iter(range(301, 310)).__next__
            self._results = {}
            self._thinking_requests = {}
            self._thinking_lock = threading.Lock()
            self.result_queue = Queue()
            self.requests = []

        def _send_request(self, request: object) -> None:
            self.requests.append(_send_real_request(request, mode="strict"))

        def _start_dispatch_threads(self) -> None:
            pass

        def _handle_background_error(self) -> None:
            pass

        def _get_logprob_params(self, request: GenerationRequest) -> None:
            return None

        def respond(
            self,
            cid: int,
            tokens: list[int],
            finish: FinishReason,
            *,
            effective_max_tokens: int | None = None,
        ) -> None:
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
                        effective_max_tokens=effective_max_tokens,
                    ),
                )
            )
            assert self.dispatch_result_task()

    proxy = _Proxy()
    # Prompt length 8 with cp_size=2, max_seq_len=10, max_tokens=5, 1-token budget,
    # and 2-token closing tag [30, 31].
    req = GenerationRequest(
        [1, 2, 3, 4, 5, 6, 7, 28],
        sampling_params=SamplingParams(
            end_id=2,
            max_tokens=6 if worker_effective_max == 6 else 5,
            logits_processor=BuiltinThinkingBudgetLogitsProcessor(1, [28], [30, 31]),
        ),
    )
    res = proxy.submit(req)
    proxy.respond(
        req.id, [10, 12], FinishReason.NOT_FINISHED, effective_max_tokens=worker_effective_max
    )
    assert isinstance(proxy.requests[1], CancellingRequest)
    proxy.respond(req.id, [12], FinishReason.CANCELLED)
    if expect_truncated:
        assert len(proxy.requests) == 2
        done = res.result(timeout=2)
        assert done.outputs[0].finish_reason == "length"
        assert done.outputs[0].token_ids == [10, 30]
    else:
        assert len(proxy.requests) == 3
        phase_two = proxy.requests[2]
        assert isinstance(phase_two, GenerationRequest)
        assert phase_two.prompt_token_ids == [1, 2, 3, 4, 5, 6, 7, 28, 10, 30, 31]
        if worker_effective_max == 6:
            assert phase_two.sampling_params.max_tokens == 3
            # Second cutoff on Phase 2 without worker_effective_max must honor remaining=3
            # and synthesize closing token 30 (stale fallback _max_tokens=2 would emit 0).
            proxy.respond(phase_two.id, [28, 11, 12], FinishReason.NOT_FINISHED)
            assert isinstance(proxy.requests[3], CancellingRequest)
            proxy.respond(phase_two.id, [12], FinishReason.CANCELLED)
            assert len(proxy.requests) == 4
            done = res.result(timeout=2)
            assert done.outputs[0].finish_reason == "length"
            assert done.outputs[0].token_ids == [10, 30, 31, 28, 11, 30]
        else:
            assert phase_two.sampling_params.max_tokens == 2
            proxy.respond(phase_two.id, [20, 21], FinishReason.LENGTH)
            done = res.result(timeout=2)
            assert done.outputs[0].finish_reason == "length"
            assert done.outputs[0].token_ids == [10, 30, 31, 20, 21]


def test_worker_publish_emits_effective_max_tokens_on_first_row_only() -> None:
    from types import SimpleNamespace

    from tensorrt_llm.bindings.executor import FinishReason
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        record_request_effective_max_tokens,
        reset_worker_wire_state,
        worker_decode_raw_frame,
        worker_publish_responses,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        proxy_decode_raw_frame,
        proxy_send_request,
    )
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    req_q = _CapQueue(key)
    res_q = _CapQueue(key)
    # 1. Decode-before-publish with proxy_holds_results=True (_results[cid] is None):
    # _reconstruct_generation_request pre-creates stream state with effective_max_tokens=0;
    # record_request_effective_max_tokens populates the cap (2) before publishing.
    wire_req = GenerationRequest(
        [1, 2, 3, 4, 5, 6, 7, 28], sampling_params=SamplingParams(max_tokens=5), streaming=True
    ).set_id(77)
    assert proxy_send_request(req_q, wire_req, mode="strict")
    worker = _fake_worker(_results={77: None}, result_queue=res_q)
    try:
        (decoded_req,) = worker_decode_raw_frame(req_q.sent[0], key, worker=worker)
        assert isinstance(decoded_req, GenerationRequest) and decoded_req._decoded_from_proto_wire
        decoded_req._wire_effective_max_tokens = 2
        record_request_effective_max_tokens(worker, decoded_req.id, 2)
        step1 = ZmqStepResponse(
            client_id=77,
            request_id=77,
            result=ZmqStepResult(
                output_token_ids=[[10]],
                is_final=False,
                is_request_done=False,
                finish_reasons=[FinishReason.NOT_FINISHED],
            ),
        )
        step2 = ZmqStepResponse(
            client_id=77,
            request_id=77,
            result=ZmqStepResult(
                output_token_ids=[[11]],
                is_final=False,
                is_request_done=False,
                finish_reasons=[FinishReason.NOT_FINISHED],
            ),
        )
        step3 = ZmqStepResponse(
            client_id=77,
            request_id=77,
            result=ZmqStepResult(
                output_token_ids=[[12]],
                is_final=True,
                is_request_done=True,
                finish_reasons=[FinishReason.LENGTH],
            ),
        )
        # Same-batch [step1, step2] emits effective_max_tokens on row 1 only; next batch omits it.
        assert worker_publish_responses(worker, [step1, step2], mode="strict")
        assert worker_publish_responses(worker, [step3], mode="strict")
        decoded1, decoded2 = proxy_decode_raw_frame(res_q.sent[0], key)
        (decoded3,) = proxy_decode_raw_frame(res_q.sent[1], key)
        assert not isinstance(decoded1, ErrorResponse)
        assert decoded1.result.effective_max_tokens == 2
        assert not isinstance(decoded2, ErrorResponse)
        assert not decoded2.result.effective_max_tokens
        assert not isinstance(decoded3, ErrorResponse)
        assert not decoded3.result.effective_max_tokens

        # 2. Decode-before-publish fallback via _results[cid]._generation_request._wire_effective_max_tokens.
        wire_req2 = GenerationRequest(
            [1, 2, 3, 4], sampling_params=SamplingParams(max_tokens=5), streaming=True
        ).set_id(78)
        assert proxy_send_request(req_q, wire_req2, mode="strict")
        (decoded_req2,) = worker_decode_raw_frame(req_q.sent[1], key, worker=worker)
        decoded_req2._wire_effective_max_tokens = 3
        worker._results[78] = SimpleNamespace(
            sampling_params=decoded_req2.sampling_params,
            _streaming=True,
            _generation_request=decoded_req2,
            _logprob_params=None,
            clear_logprob_params=lambda: None,
        )
        r78 = ZmqStepResponse(
            client_id=78,
            request_id=78,
            result=ZmqStepResult(
                output_token_ids=[[15]],
                is_final=True,
                is_request_done=True,
                finish_reasons=[FinishReason.LENGTH],
            ),
        )
        assert worker_publish_responses(worker, [r78], mode="strict")
        (decoded78,) = proxy_decode_raw_frame(res_q.sent[2], key)
        assert not isinstance(decoded78, ErrorResponse)
        assert decoded78.result.effective_max_tokens == 3
    finally:
        reset_worker_wire_state(worker)


@pytest.mark.parametrize(
    ("max_tokens", "recorded", "pair", "replay_first"),
    [
        (64, 64, (28, True), False),
        (None, 123, (28, False), False),
        (16, 16, (16, False), False),
        (64, 64, (28, True), True),
    ],
)
def test_worker_first_row_reports_the_admitted_max_tokens(
    max_tokens: int | None, recorded: int, pair: tuple[int, bool], replay_first: bool
) -> None:
    """Admission can lower the budget the worker recorded; the first row reports the lower one.

    It is flagged as clamped only when the caller's own limit was above it.
    """
    import queue
    from types import SimpleNamespace

    import torch

    from tensorrt_llm._torch.pyexecutor.engine.multimodal import validate_mrope_positions
    from tensorrt_llm._torch.pyexecutor.llm_request import (
        LlmRequestState,
        executor_request_to_llm_request,
    )
    from tensorrt_llm._torch.pyexecutor.response_utils import prepare_response
    from tensorrt_llm.executor.base_worker import BaseWorker
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        reset_worker_wire_state,
        worker_decode_raw_frame,
        worker_publish_responses,
    )
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        proxy_decode_raw_frame,
        proxy_send_request,
    )
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    req_q = _CapQueue(key)
    res_q = _CapQueue(key)
    enqueued = []
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker._lora_manager = None
    worker.mapping = Mapping()
    worker.max_seq_len = 128
    worker.engine = SimpleNamespace(
        is_generation_model=True, enqueue_request=lambda request: enqueued.append(request) or 1
    )
    worker._results = {79: None}
    worker._error_queue = queue.Queue()
    worker._refused_client_ids = set()
    worker.result_queue = res_q
    worker.frontend_result_queues = None
    # A preprocessed input: a long video's source clock puts the last of five prompt positions
    # at 100, so decoding starts at 5 + 96 in a rotary table of 128 positions.
    positions = torch.tensor([0, 1, 1, 1, 100]).reshape(1, 1, 5).expand(3, 1, 5).contiguous()
    mrope_config = {
        "mrope_position_ids": positions,
        "mrope_position_deltas": torch.tensor([[96]]),
    }
    wire_req = GenerationRequest(
        [1, 2, 3, 4, 5],
        sampling_params=SamplingParams(max_tokens=max_tokens, end_id=2),
        streaming=True,
        multimodal_params=MultimodalParams(multimodal_data={"mrope_config": mrope_config}),
    ).set_id(79)
    assert proxy_send_request(req_q, wire_req, mode="strict")
    try:
        (decoded_req,) = worker_decode_raw_frame(req_q.sent[0], key, worker=worker)
        worker._enqueue_request(decoded_req)
        # The worker records the caller's limit, or max_seq_len - prompt_len without one, before
        # the engine admits the request.
        assert decoded_req._wire_effective_max_tokens == recorded
        request = executor_request_to_llm_request(
            1, enqueued[0], child_req_ids=[], exclude_last_generation_logits=False
        )
        validate_mrope_positions(
            request,
            request.py_multimodal_data["mrope_config"],
            128,
            0,
            can_finish_disagg_on_first_token=True,
        )
        # Decoding stops at the last table position, 127: at most 28 tokens.
        limit = request.py_max_new_tokens

        def generate(token: int, replay: bool = False) -> None:
            if replay:
                # Moves the generated token into the prompt and keeps the rest of the budget.
                request.reset_for_recompute(128)
            request.state = LlmRequestState.GENERATION_IN_PROGRESS
            request.add_new_tokens([token])

        generate(10)
        if replay_first:
            generate(11, replay=True)
        assert worker_publish_responses(worker, [prepare_response(request)], mode="strict")
        (first_row,) = proxy_decode_raw_frame(res_q.sent[0], key)
        assert not isinstance(first_row, ErrorResponse)
        first = first_row.result
        assert (limit, limit < (max_tokens or 0)) == pair
        assert (first.effective_max_tokens, first.max_tokens_clamped) == pair
        generate(12, replay=not replay_first)
        # The request's limit stays after the replay, and a later row with new context counters
        # repeats neither field.
        setattr(request, "py_ctx_num_chunks", 1)
        later = prepare_response(request)
        assert (request.py_max_new_tokens, later.result.admitted_max_tokens) == (limit - 1, limit)
        assert worker_publish_responses(worker, [later], mode="strict")
        (later_row,) = proxy_decode_raw_frame(res_q.sent[1], key)
        assert not isinstance(later_row, ErrorResponse)
        assert later_row.result.ctx_num_chunks == 1
        assert not later_row.result.effective_max_tokens and not later_row.result.max_tokens_clamped
    finally:
        reset_worker_wire_state(worker)


@pytest.mark.parametrize(
    ("entry", "own_limit", "pair"),
    [(28, None, (28, False)), ((28, True), None, (28, True)), ((28, True), 28, (28, True))],
)
def test_encoder_first_row_takes_a_limit_or_a_limit_and_its_clamp(
    entry: int | tuple[int, bool], own_limit: int | None, pair: tuple[int, bool]
) -> None:
    """A by-client entry is a bare limit or (limit, clamped); a result's own limit keeps the clamp."""
    from tensorrt_llm.executor.zmq_wire import encode_step_responses_bytes

    result = ZmqStepResult(output_token_ids=[[10]], effective_max_tokens=own_limit)
    raw = encode_step_responses_bytes(
        [ZmqStepResponse(client_id=79, request_id=79, result=result)],
        frame_seq=1,
        effective_max_tokens_by_client={79: entry},
    )
    (row,) = decode_step_frame(pb.session_pb2.ServerMessage.FromString(raw))
    assert (row.result.effective_max_tokens, row.result.max_tokens_clamped) == pair


def test_dense_embedding_bias_size_rejects_0d_and_2d_with_value_error() -> None:
    from types import SimpleNamespace

    import numpy as np

    from tensorrt_llm.executor.zmq_wire.codec import dense_embedding_bias_size

    for bad in (np.array(1.0, dtype=np.float32), np.zeros((2, 2), dtype=np.float32)):
        with pytest.raises(ValueError, match="embedding_bias must be 1D"):
            dense_embedding_bias_size(SimpleNamespace(embedding_bias=bad, logit_bias=None))
    assert (
        dense_embedding_bias_size(
            SimpleNamespace(embedding_bias=np.zeros((4,), dtype=np.float32), logit_bias=None)
        )
        == 4
    )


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
        {"image": {"extra": object()}},
        {"image": {"a.b": [1, 2]}},
        {"image": {None: [1, 2]}},
    ],
    ids=["non_pod", "dotted_key", "none_key"],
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
    assert mi["image.flags"] == [True, False]
    assert mi["image.tags"] == ["a", "b"]


def test_failed_encode_unlinks_the_shm_it_wrote(monkeypatch: pytest.MonkeyPatch) -> None:
    pid_prefix = f"trtllm_se_{os.getpid()}_"
    root = wc._shm_root_dir()

    def _segments() -> set[str]:
        return {p.name for p in root.iterdir() if p.name.startswith(pid_prefix)}

    created: list[Path] = []
    orig_write_shm_bytes = wc.write_shm_bytes

    def _recording_write_shm_bytes(data: bytes | bytearray | memoryview) -> object:
        loc = orig_write_shm_bytes(data)
        created.append(wc._shm_path_for_name(loc.name))
        return loc

    monkeypatch.setattr(wc, "write_shm_bytes", _recording_write_shm_bytes)

    before = _segments()
    req_ok = _MockGenerationRequest(
        id=92,
        prompt_token_ids=[1, 2, 3],
        sampling_params=_MockSamplingParams(),
        multimodal_params={
            "multimodal_data": {
                "image": {
                    "pixel_values": _make_f32_tensor((2, 4), [float(i) for i in range(8)]),
                }
            }
        },
    )
    req_fail = _MockGenerationRequest(
        id=93,
        prompt_token_ids=[1, 2, 3],
        sampling_params=_MockSamplingParams(),
        multimodal_params={"multimodal_data": {"image": {"bad_object": object()}}},
    )
    with pytest.raises(TypeError):
        encode_generation_requests(
            [req_ok, req_fail],
            strict=False,
            delivery_pref=(pb.common_pb2.TENSOR_DELIVERY_SHM,),
            max_inline_bytes=0,
        )
    assert len(created) >= 1
    assert all(not p.exists() for p in created)
    assert _segments() == before


def _shutdown_sentinel_no_peer_child(result_q: object) -> None:
    import zmq as _zmq

    from tensorrt_llm.executor.ipc import IpcQueue
    from tensorrt_llm.executor.zmq_wire.worker_bridge import send_shutdown_sentinel

    q = IpcQueue(
        is_server=True,
        socket_type=_zmq.PAIR,
        name="t_sentinel_no_peer_child",
        serve_engine_wire_enabled=True,
    )
    try:
        result_q.put(("ready", None))
        sent = send_shutdown_sentinel(q)
        result_q.put(("done", sent))
    except BaseException as exc:  # noqa: BLE001 - report child failure to parent
        result_q.put(("error", repr(exc)))
    finally:
        q.close()


@pytest.mark.skipif(not HAS_PYZMQ, reason="pyzmq not installed")
def test_shutdown_sentinel_does_not_block_without_a_peer() -> None:
    import multiprocessing
    import queue as _queue

    ctx = multiprocessing.get_context("spawn")
    result_q = ctx.Queue()
    proc = ctx.Process(target=_shutdown_sentinel_no_peer_child, args=(result_q,))
    proc.start()
    try:
        try:
            ready_tag, _ = result_q.get(timeout=120.0)
        except _queue.Empty:
            pytest.fail("Child process failed to bind IpcQueue within timeout")
        assert ready_tag == "ready"

        try:
            done_tag, payload = result_q.get(timeout=10.0)
        except _queue.Empty:
            pytest.fail("send_shutdown_sentinel blocked without a peer")
        assert done_tag == "done", f"Unexpected child error: {payload}"
        assert payload is False
        proc.join(timeout=60.0)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5.0)
        result_q.close()
        result_q.join_thread()


def test_embedding_bias_sparse_and_dense_validation() -> None:
    import torch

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

    # The wire narrows a value to float32 before admission checks it: the largest value that
    # rounds to float32 max arrives as float32 max, which admission accepts as it does when the
    # value is submitted directly (test_embedding_bias_rejection_is_per_request). The sparse and
    # dense forms agree, and from the value that rounds to inf the dense form is rejected.
    overflow = 2.0**128 - 2.0**103
    largest = math.nextafter(overflow, 0.0)
    float32_max = struct.unpack("<f", bytes.fromhex("ffff7f7f"))[0]
    dense_list = [0.0, 0.0, 0.0, largest, -largest]
    forms = (
        ((3, largest), (4, -largest)),
        dense_list,
        torch.tensor(dense_list, dtype=torch.float64),
    )
    for offset, bias in enumerate(forms):
        sp = SamplingParams(max_tokens=4, embedding_bias=bias)
        req = GenerationRequest([1, 2, 3], sampling_params=sp).set_id(203 + offset)
        rebuilt = _send_real_request(req, mode="strict", worker=types.SimpleNamespace(vocab_size=5))
        assert rebuilt.sampling_params.embedding_bias == ((3, float32_max), (4, -float32_max))
    for offset, value in enumerate((overflow, -overflow)):
        sp = SamplingParams(max_tokens=4, embedding_bias=[0.0, value])
        req = GenerationRequest([1, 2, 3], sampling_params=sp).set_id(206 + offset)
        with pytest.raises(StrictProtoWireError, match="values must be finite"):
            _send_real_request(req, mode="strict")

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

    from tensorrt_llm.bindings.executor import RequestPerfMetrics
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
    res = require_step_result(out[0])
    tb_out = res.time_breakdown_metrics
    assert tb_out is not None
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
    assert isinstance(rpm, RequestPerfMetrics)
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

    # Known target token with NaN logprob must keep its target_tid and rank instead of triggering
    # the missing-target fallback onto a finite-score candidate.
    nan_prompt_entries = [{10: Logprob(float("nan"), 1), 20: Logprob(-0.5, 2)}]
    nan_gen_entries = [[{10: Logprob(float("nan"), 1), 20: Logprob(-0.5, 2)}]]
    nan_rsp = ResponseWrapper(
        ZmqStepResponse(
            client_id=307,
            request_id=307,
            result=ZmqStepResult(
                is_final=True,
                is_request_done=True,
                output_token_ids=[[10]],
                log_probs=nan_gen_entries,
                finish_reasons=[ZmqFinishReason.END_ID],
                row_flags=wc.ROW_FLAG_FIRST_ROW | wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
            ),
        ),
        LogProbsResult(prompt=nan_prompt_entries),
        None,
    )
    nan_smsg = encode_step_responses(
        [nan_rsp],
        frame_seq=4,
        prompt_token_ids_by_client={307: [1]},
        first_gen_token_by_client={307: 10},
    )
    nan_dec = decode_step_frame(nan_smsg)[0]
    nan_p0 = nan_dec.result.prompt_logprobs["entries"][0]
    assert list(nan_p0.keys())[0] == 10
    assert nan_dec.result.prompt_logprobs["ids"] == [10]
    assert math.isnan(nan_p0[10].logprob) and nan_p0[10].rank == 1
    assert nan_p0[20].rank == 2
    nan_g0 = nan_dec.result.log_probs[0][0]
    assert list(nan_g0.keys())[0] == 10
    assert math.isnan(nan_g0[10].logprob) and nan_g0[10].rank == 1
    assert nan_g0[20].rank == 2

    # Streaming chunk 2+ cached prompt_logprobs, out-of-top-k rank == k+1, and tied top-k ranks.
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
    (wrapped,) = decoded_simple
    assert isinstance(wrapped, ResponseWrapper)
    assert require_step_result(wrapped).log_probs == [[pytest.approx(-7.2)]]
    assert wrapped.logprobs is not None
    assert wrapped.logprobs.prompt == [pytest.approx(-9.5), pytest.approx(-0.3)]


def test_apply_batched_logits_processor_roundtrip() -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import SamplingParams

    sp = SamplingParams(max_tokens=4, apply_batched_logits_processor=True)
    req = GenerationRequest([1, 2, 3], sampling_params=sp).set_id(305)
    rebuilt = _send_real_request(req, mode="strict")
    assert rebuilt.sampling_params.apply_batched_logits_processor is True


def test_embedding_bias_time_breakdown_and_auto_hmac_invariants() -> None:
    """Verify zero-bias preservation, ragged bias validation, TimeBreakdown edge cases, and auto HMAC guard."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_publish_responses
    from tensorrt_llm.llmapi.engine_client.zmq_wire import _build_native_time_breakdown
    from tensorrt_llm.sampling_params import SamplingParams

    # Sparse embedding_bias entries with bias == 0.0 must be preserved so invalid indices still validate.
    sp_zero = SamplingParams(max_tokens=4, embedding_bias=((-1, 0.0), (42, 0.0)))
    rebuilt = _send_real_request(
        GenerationRequest([1, 2], sampling_params=sp_zero).set_id(310), mode="strict"
    )
    assert rebuilt.sampling_params.embedding_bias == ((-1, 0.0), (42, 0.0))

    # _extract_logit_bias must raise ValueError on ragged lists, not TypeError.
    from tensorrt_llm.executor.zmq_wire.codec import _extract_logit_bias

    with pytest.raises(ValueError, match="1D"):
        _extract_logit_bias(_MockSamplingParams(embedding_bias=[1.0, [2.0]]))

    # Pre-built TimeBreakdown proto with perf=None must not raise AttributeError.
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

    # Skipped sampler in intermediate ctx_chunk restores sample_*_time as None, not base_s.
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

    # worker_publish_responses must not pop worker._results before checking queue hmac_key in auto mode.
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
    assert require_step_result(decoded).output_token_ids == [[11, 2], [22, 33]]
    assert require_step_result(decoded).is_request_done is False
    assert require_step_result(decoded).is_final is False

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
    assert require_step_result(decoded_done).is_request_done is True
    assert require_step_result(decoded_done).is_final is True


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


def test_strict_queue_kv_transfer_mode_shm_cleanup_timing_and_state_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify strict queue guards, KvCacheTransferMode enum, SHM cleanup, timing, and state reset."""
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
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "auto")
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

    # 5. Unreached timing milestones (omitted optional fields) stay 0 / timedelta(0) instead of
    #    fabricating arrival_time, and host_accept_ns-only timing does not fabricate
    #    RequestPerfMetrics when disabled.
    unreached = {
        "host_accept_ns": 100_000_000_000,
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
    assert require_step_result(decoded_anchor).request_perf_metrics is None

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

    def _sent_consumed_seq() -> int:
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
        return int(cmsg_check.submit_batch.consumed_frame_seq)

    seq9_smsg = encode_step_responses(
        [
            ZmqStepResponse(
                client_id=707,
                request_id=707,
                result=ZmqStepResult(
                    is_final=True,
                    is_request_done=True,
                    output_token_ids=[[1]],
                    finish_reasons=[ZmqFinishReason.END_ID],
                ),
            )
        ],
        frame_seq=9,
    )
    proxy_decode_raw_frame(
        pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, seq9_smsg.SerializeToString(), key),
        key,
        frontend_id=0,
    )
    assert _sent_consumed_seq() == 9
    reset_proxy_wire_state(0)
    assert _sent_consumed_seq() == 0

    cap_w = _CapQueue(key)
    seq_worker = _fake_worker(result_queue=cap_w)

    def _publish_and_get_frame_seq() -> int:
        assert worker_publish_responses(
            seq_worker,
            [
                ZmqStepResponse(
                    client_id=707,
                    request_id=707,
                    result=ZmqStepResult(
                        is_final=True,
                        is_request_done=True,
                        output_token_ids=[[1]],
                        finish_reasons=[ZmqFinishReason.END_ID],
                    ),
                )
            ],
            mode="strict",
        )
        _, _, w_payload = unpack_raw_frame(cap_w.sent[-1], key)
        smsg_check = pb.session_pb2.ServerMessage()
        smsg_check.ParseFromString(w_payload)
        return int(smsg_check.frame.frame_seq)

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge as worker_bridge_mod

    with monkeypatch.context() as mp:
        mp.setattr(worker_bridge_mod, "_PUBLISH_HELPERS", None)
        mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
        assert _publish_and_get_frame_seq() == 1
        assert _publish_and_get_frame_seq() == 2
        reset_worker_wire_state()
        assert _publish_and_get_frame_seq() == 1
    worker_bridge_mod._PUBLISH_HELPERS = None
    reset_worker_wire_state()

    # 8. worker_publish_responses preserves worker._results for unsent clients on send failure.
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
        _results={708: object()},
    )
    with monkeypatch.context() as mp:
        mp.setattr(worker_bridge_mod, "_PUBLISH_HELPERS", None)
        mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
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
    worker_bridge_mod._PUBLISH_HELPERS = None
    assert popped_ids == []
    assert 708 in failing_w._results


def test_worker_bridge_and_codec_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify worker-bridge error draining, startup, beam alignment, ctx chunks, and fallback."""
    import queue as _queue
    import threading
    import time

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor import worker as worker_mod
    from tensorrt_llm.executor.ipc import RawServeEngineFrame
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import ErrorResponse, WorkerCommIpcAddrs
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

    # worker_publish_responses re-checks _has_background_error() per response so a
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

    # worker_main calls worker.start() before queueing an ErrorResponse from wire decode,
    # ensuring the response thread drains it to the result lane even when it is the very first request.
    first_err_req = pb.request_pb2.Request(handle=8021, request_id="bad-first", prompt_tokens=[1])
    first_err_req.stop.max_tokens = 4
    first_err_req.mm.mode = pb.request_pb2.MULTIMODAL_MODE_MEDIA
    first_err_req.mm.media.add(modality=pb.common_pb2.MODALITY_IMAGE, url="https://invalid.example")
    first_err_cmsg = pb.session_pb2.ClientMessage(
        submit_batch=pb.session_pb2.SubmitBatch(requests=[first_err_req])
    )
    first_err_raw = RawServeEngineFrame(
        pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, first_err_cmsg.SerializeToString(), key)
    )
    sentinel_raw = RawServeEngineFrame(pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, 0, b"", key))

    req_inbox: _queue.Queue[object] = _queue.Queue()
    res_outbox: _queue.Queue[bytes] = _queue.Queue()
    started_before_error = threading.Event()
    worker_started_calls: list[bool] = []

    class _FakeIpcQueue:
        def __init__(self, *args: object, name: str = "", **kwargs: object) -> None:
            del args, kwargs
            self.name = name
            self.hmac_key = key
            self.parse_gate: object = None
            self.queue = self

        def get(self) -> object:
            return req_inbox.get(timeout=5.0)

        def send_raw(self, data: bytes) -> None:
            res_outbox.put(data)

        def send_raw_noblock(self, data: bytes, **_kwargs: object) -> bool:
            res_outbox.put(data)
            return True

        def notify_with_retry(self, _msg: object) -> bool:
            return True

    class _StubEngine:
        def can_enqueue_requests(self) -> bool:
            return True

        def await_responses(self, timeout: object = None) -> list[object]:
            del timeout
            time.sleep(0.01)
            return []

    class _StubWorker:
        def __init__(self, **_kwargs: object) -> None:
            self.engine = _StubEngine()
            self.result_queue: object = None
            self.postproc_queues: object = None
            self.frontend_result_queues: object = None
            self.proxy_holds_results = False
            self.enable_postprocess_parallel = False
            self._refused_client_ids: set[int] = set()
            self._results: dict[int, object] = {}
            self._await_response_helper = base_worker.AwaitResponseHelper(self)
            self._stop_event = threading.Event()
            self._resp_thread: threading.Thread | None = None

        def _has_background_error(self) -> bool:
            return False

        def _pop_result(self, _cid: int) -> None:
            return None

        def set_result_queue(self, q: object) -> None:
            self.result_queue = q

        def block_subordinates(self) -> None:
            return None

        def start(self) -> None:
            worker_started_calls.append(True)
            if self._resp_thread is not None:
                return
            started_before_error.set()

            def _drain_loop() -> None:
                while not self._stop_event.is_set():
                    self._await_response_helper(timeout=0.02)

            self._resp_thread = threading.Thread(target=_drain_loop, daemon=True)
            self._resp_thread.start()

        def __enter__(self) -> "_StubWorker":
            return self

        def __exit__(self, _exc_type: object, _exc_val: object, _exc_tb: object) -> bool:
            self._stop_event.set()
            if self._resp_thread is not None:
                self._resp_thread.join(timeout=5.0)
            return False

    class _StubComm:
        def barrier(self) -> None:
            return None

        def allgather(self, value: object) -> list[object]:
            return [value]

    req_inbox.put(first_err_raw)
    with monkeypatch.context() as mp:
        mp.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
        mp.setattr(worker_mod, "mpi_comm", lambda: _StubComm())
        mp.setattr(worker_mod, "mpi_rank", lambda: 0)
        mp.setattr(worker_mod, "set_mpi_session_cpp", lambda _comm: None)
        mp.setattr(worker_mod, "IpcQueue", _FakeIpcQueue)
        mp.setattr(worker_mod, "FusedIpcQueue", _FakeIpcQueue)

        worker_errors: list[BaseException] = []

        def _run_worker_main() -> None:
            try:
                worker_mod.worker_main(
                    worker_queues=WorkerCommIpcAddrs(
                        request_queue_addr=("inproc://req", key),
                        worker_init_status_queue_addr=("inproc://status", key),
                        result_queue_addr=("inproc://res", key),
                    ),
                    log_level="error",
                    worker_cls=_StubWorker,
                    ready_signal="READY",
                )
            except BaseException as exc:
                worker_errors.append(exc)

        wt = threading.Thread(target=_run_worker_main, daemon=True)
        wt.start()
        try:
            err_frame = res_outbox.get(timeout=5.0)
            decoded_first_err = proxy_decode_raw_frame(err_frame, key)
            assert decoded_first_err is not None and len(decoded_first_err) == 1
            assert isinstance(decoded_first_err[0], ErrorResponse)
            assert decoded_first_err[0].client_id == 8021
            assert started_before_error.is_set()
            assert len(worker_started_calls) >= 1
        finally:
            req_inbox.put(sentinel_raw)
            wt.join(timeout=5.0)
        assert not wt.is_alive()
        assert worker_errors == []

    # Both beam_width_array=[1, 2] with best_of=1 AND explicit use_beam_search=True with
    # best_of=1 (no beam_width_array) roundtrip cleanly via SamplingParams.use_beam_search.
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

    # Malformed KvHintsSnapshot fails as ErrorResponse even in auto mode (not dropped).
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "auto")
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

    # Multi-beam frame where beam 0 has cum_log_probs=None/log_probs=None and beam 1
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
    result = require_step_result(decoded_beam)
    assert result.output_token_ids == [[10], [20]]
    assert result.cum_log_probs is not None
    assert len(result.cum_log_probs) == 2
    assert result.cum_log_probs[0] is None
    assert result.cum_log_probs[1] == pytest.approx(-0.5)
    assert result.log_probs is not None
    assert len(result.log_probs) == 2
    assert result.log_probs[0] is None
    assert result.log_probs[1] == [pytest.approx(-0.5)]

    # ZmqStepResult carries ctx_computed_tokens / ctx_first_begin / ctx_num_chunks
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

    # struct.error during multimodal hash packing falls back to pickle in auto mode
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

    # Request with scheduling_params=None roundtrips with rebuilt.scheduling_params is None.
    req_no_sched = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4),
        scheduling_params=None,
    ).set_id(809)
    rebuilt_no_sched = _send_real_request(req_no_sched, mode="strict")
    assert isinstance(rebuilt_no_sched, GenerationRequest)
    assert rebuilt_no_sched.scheduling_params is None


def test_multimodal_media_mode_rejection() -> None:
    """MULTIMODAL_MODE_MEDIA is rejected both in worker reconstruction and uncarried_field_reason."""
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.codec import uncarried_field_reason
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        _reconstruct_generation_request,
        worker_decode_raw_frame,
    )

    key = os.urandom(32)
    media_req = pb.request_pb2.Request(handle=901, request_id="mm-media", prompt_tokens=[1, 2, 3])
    media_req.stop.max_tokens = 4
    media_req.mm.mode = pb.request_pb2.MULTIMODAL_MODE_MEDIA
    item = media_req.mm.media.add()
    item.modality = pb.common_pb2.MODALITY_IMAGE
    item.url = "https://example.invalid/img.png"

    cmsg = pb.session_pb2.ClientMessage(
        submit_batch=pb.session_pb2.SubmitBatch(requests=[media_req])
    )
    decoded = decode_submit_batch(cmsg)[0]
    assert decoded.mm is not None and decoded.mm["mode"] == "media"

    # Direct reconstruction raises StrictProtoWireError instead of producing empty MultimodalParams.
    with pytest.raises(StrictProtoWireError, match="MULTIMODAL_MODE_MEDIA"):
        _reconstruct_generation_request(decoded)

    # Through worker_decode_raw_frame, _decode_and_reconstruct_or_error isolates it as an ErrorResponse.
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cmsg.SerializeToString(), key)
    (out,) = worker_decode_raw_frame(raw, key)
    assert isinstance(out, ErrorResponse)
    assert out.client_id == 901
    assert "MULTIMODAL_MODE_MEDIA" in str(out.error_msg)

    # Client-side uncarried_field_reason rejects non-Mapping multimodal_params with media.
    native_mm_with_media = types.SimpleNamespace(
        media=[{"modality": "image", "url": "https://example.invalid/img.png"}]
    )
    req_obj = types.SimpleNamespace(sampling_params=None, multimodal_params=native_mm_with_media)
    reason = uncarried_field_reason(req_obj)
    assert reason is not None and "media" in reason


def test_beam_logprobs_simple_format_guard() -> None:
    """Beam search with logprobs=0 and logprob_rank=False does not set logprobs_simple_format."""
    from tensorrt_llm.executor.zmq_wire.worker_bridge import _build_native_sampling_params

    req = pb.request_pb2.Request(handle=902, request_id="beam-lp0", prompt_tokens=[1, 2])
    req.sampling.beam_width = 2
    req.stop.max_tokens = 4
    req.output.logprobs = 0
    req.output.logprob_rank = False

    cmsg = pb.session_pb2.ClientMessage(submit_batch=pb.session_pb2.SubmitBatch(requests=[req]))
    dreq = decode_submit_batch(cmsg)[0]
    sp = _build_native_sampling_params(dreq)
    assert sp.use_beam_search is True
    assert sp.best_of == 2
    assert sp.logprobs == 0
    assert sp.logprobs_simple_format is False


def test_strict_postproc_raises_before_mutating_worker() -> None:
    """worker_publish_responses raises StrictProtoWireError when mode='strict' and enable_postproc=True."""
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_publish_responses

    refused: set[int] = set()
    aborted: list[int] = []
    worker = _fake_worker(
        result_queue=None,
        _refused_client_ids=refused,
        abort_request=aborted.append,
    )
    rsp = ZmqStepResponse(
        client_id=903,
        request_id=903,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[10]],
            mm_embedding_handles=[b"unsupported"],
        ),
    )
    with pytest.raises(StrictProtoWireError, match="postprocess workers"):
        worker_publish_responses(worker, [rsp], mode="strict", enable_postproc=True)
    assert refused == set()
    assert aborted == []
    assert worker.popped == []


def test_reserved_list_key_rejected() -> None:
    """_flatten_model_inputs rejects dict key '__list__' with TypeError."""
    req = _MockGenerationRequest(
        id=904,
        prompt_token_ids=[1, 2, 3],
        sampling_params=_MockSamplingParams(),
        multimodal_params={"multimodal_data": {"image": {"__list__": {"0": 1}}}},
    )
    with pytest.raises(TypeError, match="__list__"):
        encode_generation_requests([req], strict=False)


def test_client_first_gen_token_worker_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_CLIENT_FIRST_GEN_TOKEN and _CLIENT_PROMPT_LP_SENT isolate per worker and match weakref.proxy."""
    import weakref

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.result import LogProbsResult, ResponseWrapper

    class _WeakrefWorker:
        def __init__(self, **attrs: object) -> None:
            for k, v in attrs.items():
                setattr(self, k, v)

    key = os.urandom(32)
    q_a = _CapQueue(key)
    q_b = _CapQueue(key)
    shared_cid = 905

    prompt_req_a = types.SimpleNamespace(prompt_token_ids=[1, 99])
    prompt_req_b = types.SimpleNamespace(prompt_token_ids=[1, 99])
    sp_n2 = types.SimpleNamespace(use_beam_search=False, n=2, best_of=2)
    popped_a: list[int] = []
    worker_a = _WeakrefWorker(
        result_queue=q_a,
        frontend_result_queues=None,
        _refused_client_ids=set(),
        _has_background_error=lambda: False,
        _pop_result=popped_a.append,
        popped=popped_a,
        _results={
            shared_cid: types.SimpleNamespace(
                _generation_request=prompt_req_a,
                _streaming=True,
                sampling_params=sp_n2,
            )
        },
    )
    worker_b = _fake_worker(
        result_queue=q_b,
        _results={
            shared_cid: types.SimpleNamespace(
                _generation_request=prompt_req_b,
                _streaming=True,
                sampling_params=sp_n2,
            )
        },
    )
    monkeypatch.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)

    # Chunk 1 on worker_a (via weakref.proxy, as AwaitResponseHelper passes) records
    # first_gen_token=100; chunk 1 on worker_b records first_gen_token=200.
    plp_a = [
        {10: Logprob(-0.1, 1), 99: Logprob(-2.0, 5)},
        {10: Logprob(-0.2, 1), 100: Logprob(-1.5, 4)},
    ]
    plp_b = [
        {10: Logprob(-0.1, 1), 99: Logprob(-2.0, 5)},
        {10: Logprob(-0.2, 1), 200: Logprob(-1.8, 6)},
    ]
    worker_bridge.reset_worker_wire_state()
    try:
        chunk1_a = ResponseWrapper(
            ZmqStepResponse(
                client_id=shared_cid,
                request_id=shared_cid,
                result=ZmqStepResult(
                    is_final=False, is_request_done=False, output_token_ids=[[100]]
                ),
            ),
            LogProbsResult(prompt=plp_a),
            None,
        )
        chunk1_b = ResponseWrapper(
            ZmqStepResponse(
                client_id=shared_cid,
                request_id=shared_cid,
                result=ZmqStepResult(
                    is_final=False, is_request_done=False, output_token_ids=[[200]]
                ),
            ),
            LogProbsResult(prompt=plp_b),
            None,
        )
        proxy_a = weakref.proxy(worker_a)
        assert id(proxy_a) != id(worker_a)
        assert worker_bridge.worker_publish_responses(proxy_a, [chunk1_a], mode="strict") is True
        assert worker_bridge.worker_publish_responses(worker_b, [chunk1_b], mode="strict") is True

        key_a = worker_bridge._worker_state_key(worker_a, create=False)
        key_b = worker_bridge._worker_state_key(worker_b, create=False)
        assert key_a == worker_bridge._worker_state_key(proxy_a, create=False)
        assert key_a != key_b
        assert worker_bridge._CLIENT_FIRST_GEN_TOKEN[(key_a, shared_cid)] == 100
        assert (key_a, shared_cid, 0) in worker_bridge._CLIENT_PROMPT_LP_SENT
        assert worker_bridge._CLIENT_FIRST_GEN_TOKEN[(key_b, shared_cid)] == 200
        assert (key_b, shared_cid, 0) in worker_bridge._CLIENT_PROMPT_LP_SENT

        # Resetting real worker_a evicts entries published through weakref.proxy(worker_a)
        # without clobbering worker_b.
        worker_bridge.reset_worker_wire_state(worker_a)
        assert (key_a, shared_cid) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN
        assert (key_a, shared_cid, 0) not in worker_bridge._CLIENT_PROMPT_LP_SENT
        assert worker_bridge._CLIENT_FIRST_GEN_TOKEN[(key_b, shared_cid)] == 200
        assert (key_b, shared_cid, 0) in worker_bridge._CLIENT_PROMPT_LP_SENT

        # Sibling seq 1 chunk on worker_b still aligns cached prompt_logprobs[-1] to token 200.
        chunk2_b = ResponseWrapper(
            ZmqStepResponse(
                client_id=shared_cid,
                request_id=shared_cid,
                result=ZmqStepResult(
                    is_final=True,
                    is_request_done=True,
                    sequence_index=1,
                    output_token_ids=[[10]],
                ),
            ),
            LogProbsResult(prompt=plp_b),
            None,
        )
        assert worker_bridge.worker_publish_responses(worker_b, [chunk2_b], mode="strict") is True
        assert (key_b, shared_cid) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN

        _, _, payload_b2 = unpack_raw_frame(q_b.sent[-1], key)
        dec_b2 = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload_b2))[0]
        assert dec_b2.result is not None and dec_b2.result.prompt_logprobs is not None
        assert 200 in dec_b2.result.prompt_logprobs["entries"][1]
        assert dec_b2.result.prompt_logprobs["entries"][1][200].rank == 6
    finally:
        worker_bridge.reset_worker_wire_state()


def test_merged_beam_iterations_python_coalescing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Merged frame with [beam 0 iter 1, beam 1 iter 1, beam 1 iter 2] yields two step responses."""
    from tensorrt_llm.contracts.engine.v1 import _native
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    # Force the Python coalescing path in proxy_decode_raw_frame.
    monkeypatch.setattr(_native, "resolve", lambda _backend=None: None)

    key = os.urandom(32)
    rows = [
        ZmqStepResponse(
            client_id=906,
            request_id=906,
            result=ZmqStepResult(
                sequence_index=0,
                output_token_ids=[[10]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                replace_from=0,
                decoding_iter=1,
                is_final=False,
                is_request_done=False,
            ),
        ),
        ZmqStepResponse(
            client_id=906,
            request_id=906,
            result=ZmqStepResult(
                sequence_index=1,
                output_token_ids=[[20]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                replace_from=0,
                decoding_iter=1,
                is_final=False,
                is_request_done=False,
            ),
        ),
        ZmqStepResponse(
            client_id=906,
            request_id=906,
            result=ZmqStepResult(
                sequence_index=1,
                output_token_ids=[[20, 21]],
                finish_reasons=[ZmqFinishReason.END_ID],
                replace_from=0,
                decoding_iter=2,
                is_final=True,
                is_request_done=True,
            ),
        ),
    ]
    smsg = encode_step_responses(rows, frame_seq=1, iter_first=1, iter_last=2)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg.SerializeToString(), key)
    results_map = {
        906: types.SimpleNamespace(
            sampling_params=SamplingParams(max_tokens=8, use_beam_search=True, best_of=2)
        )
    }
    decoded = proxy_decode_raw_frame(raw, key, results_map=results_map)
    assert decoded is not None and len(decoded) == 2
    first, second = map(require_step_result, decoded)
    assert first.output_token_ids == [[10], [20]]
    assert first.is_final is False
    assert second.output_token_ids == [[20, 21]]
    assert second.is_final is True


def test_proxy_session_key_isolation() -> None:
    """Distinct session_key values isolate consumed_frame_seq even with frontend_id=0."""
    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        proxy_decode_raw_frame,
        proxy_send_request,
        reset_proxy_wire_state,
    )

    key = os.urandom(32)
    sess_a = object()
    sess_b = object()
    reset_proxy_wire_state(0, session_key=sess_a)
    reset_proxy_wire_state(0, session_key=sess_b)
    try:
        # Advance session A to frame_seq=11 and session B to frame_seq=27 on frontend_id=0.
        rsp_a = encode_step_responses(
            [
                ZmqStepResponse(
                    client_id=907,
                    request_id=907,
                    result=ZmqStepResult(
                        output_token_ids=[[1]], is_final=True, is_request_done=True
                    ),
                )
            ],
            frame_seq=11,
        )
        rsp_b = encode_step_responses(
            [
                ZmqStepResponse(
                    client_id=908,
                    request_id=908,
                    result=ZmqStepResult(
                        output_token_ids=[[2]], is_final=True, is_request_done=True
                    ),
                )
            ],
            frame_seq=27,
        )
        proxy_decode_raw_frame(
            pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, rsp_a.SerializeToString(), key),
            key,
            frontend_id=0,
            session_key=sess_a,
        )
        proxy_decode_raw_frame(
            pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, rsp_b.SerializeToString(), key),
            key,
            frontend_id=0,
            session_key=sess_b,
        )

        def _sent_consumed_seq(session_key: object) -> int:
            q = _CapQueue(key)
            assert (
                proxy_send_request(
                    q,
                    _real_generation_request(client_id=909),
                    mode="strict",
                    frontend_id=0,
                    session_key=session_key,
                )
                is True
            )
            _, _, payload = unpack_raw_frame(q.sent[0], key)
            cmsg = pb.session_pb2.ClientMessage()
            cmsg.ParseFromString(payload)
            return int(cmsg.submit_batch.consumed_frame_seq)

        assert _sent_consumed_seq(sess_a) == 11
        assert _sent_consumed_seq(sess_b) == 27

        # Resetting session A must not affect session B.
        reset_proxy_wire_state(0, session_key=sess_a)
        assert _sent_consumed_seq(sess_a) == 0
        assert _sent_consumed_seq(sess_b) == 27
    finally:
        reset_proxy_wire_state(0, session_key=sess_a)
        reset_proxy_wire_state(0, session_key=sess_b)


def test_profile_ack_frame_roundtrip_and_strict_queue() -> None:
    """CONTROL_RESPONSE profile ack frames roundtrip and strict profile_ack_queue rejects pickle."""
    from tensorrt_llm.executor.ipc import IpcQueue, RawServeEngineFrame
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        decode_profile_ack_raw_frame,
        send_profile_ack_frame,
    )

    key = os.urandom(32)
    cap_q = _CapQueue(key)
    assert send_profile_ack_frame(cap_q, "start", None, strict=True) is True
    assert send_profile_ack_frame(cap_q, "stop", "already active", strict=True) is True
    assert len(cap_q.sent) == 2
    assert decode_profile_ack_raw_frame(cap_q.sent[0], key) == ("start", None)
    assert decode_profile_ack_raw_frame(cap_q.sent[1], key) == ("stop", "already active")

    # Wrong channel tag must be rejected by decode_profile_ack_raw_frame.
    wrong_tag = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 1, b"{}", key)
    with pytest.raises(StrictProtoWireError, match="CONTROL_RESPONSE"):
        decode_profile_ack_raw_frame(wrong_tag, key)

    # Real strict ZeroMqQueue pair: profile ack frames succeed while pickled acks are rejected.
    if HAS_PYZMQ:
        srv_q = IpcQueue(
            is_server=True,
            name="t_profile_ack_strict_srv",
            serve_engine_wire_enabled=True,
            serve_engine_wire_strict=True,
        )
        cli_q = IpcQueue(
            srv_q.address,
            is_server=False,
            name="t_profile_ack_strict_cli",
            serve_engine_wire_enabled=True,
            serve_engine_wire_strict=True,
        )
        try:
            cli_q.setup_lazily()
            srv_q.setup_lazily()
            assert srv_q.socket is not None
            assert _pyzmq is not None
            srv_q.socket.setsockopt(_pyzmq.RCVTIMEO, 5000)

            def _get_bounded(label: str) -> object:
                assert _pyzmq is not None
                try:
                    return srv_q.get()
                except _pyzmq.Again as exc:
                    raise AssertionError(f"Timed out waiting for {label}") from exc

            assert send_profile_ack_frame(cli_q, "start", None, strict=True) is True
            frame_start = _get_bounded("start profile ack")
            assert isinstance(frame_start, RawServeEngineFrame)
            assert decode_profile_ack_raw_frame(frame_start.data, srv_q.hmac_key) == (
                "start",
                None,
            )

            assert send_profile_ack_frame(cli_q, "stop", "already active", strict=True) is True
            frame_stop = _get_bounded("stop profile ack")
            assert isinstance(frame_stop, RawServeEngineFrame)
            assert decode_profile_ack_raw_frame(frame_stop.data, srv_q.hmac_key) == (
                "stop",
                "already active",
            )

            # Pickled tuple on strict profile_ack_queue must raise StrictProtoWireError before pickle.loads.
            cli_q.put(("start", None))
            with pytest.raises(StrictProtoWireError):
                _get_bounded("strict rejection of pickled profile ack")
        finally:
            cli_q.close()
            srv_q.close()


def test_streaming_prompt_logprobs_dedup_and_seq_index_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming prompt_logprobs skip chunks 2+ per (client, seq) and only seq 0 seeds first-token cache."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.result import LogProbsResult, ResponseWrapper
    from tensorrt_llm.metrics.enums import RequestEventTiming

    key = os.urandom(32)
    q_a = _CapQueue(key)
    q_b = _CapQueue(key)
    cid_a = 920
    cid_b = 921

    gen_res_a = types.SimpleNamespace(
        _streaming=True,
        sampling_params=_MockSamplingParams(n=2),
        _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 99]),
    )
    gen_res_b = types.SimpleNamespace(
        _streaming=True,
        sampling_params=_MockSamplingParams(n=1),
        _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 99]),
    )
    worker_a = _fake_worker(result_queue=q_a, _results={cid_a: gen_res_a})
    worker_b = _fake_worker(result_queue=q_b, _results={cid_b: gen_res_b})

    monkeypatch.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
    monkeypatch.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)

    # Prompt tokens [1, 99] + seq 0's first gen token 100.
    plp_seq0 = [
        {10: Logprob(-0.1, 1), 99: Logprob(-2.0, 5)},
        {10: Logprob(-0.2, 1), 100: Logprob(-1.5, 4)},
    ]

    worker_bridge.reset_worker_wire_state()
    try:
        # 1. sequence_index=1 arriving before sequence_index=0 must NOT poison _CLIENT_FIRST_GEN_TOKEN.
        chunk1_seq1 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid_a,
                request_id=cid_a,
                result=ZmqStepResult(
                    sequence_index=1,
                    is_final=False,
                    is_request_done=False,
                    output_token_ids=[[200]],
                ),
            ),
            LogProbsResult(prompt=plp_seq0),
            None,
        )
        assert (
            worker_bridge.worker_publish_responses(worker_a, [chunk1_seq1], mode="strict") is True
        )
        key_a = worker_bridge._worker_state_key(worker_a, create=False)
        assert (key_a, cid_a) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN
        assert (key_a, cid_a, 1) in worker_bridge._CLIENT_PROMPT_LP_SENT
        _, _, payload_s1 = unpack_raw_frame(q_a.sent[-1], key)
        dec_s1 = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload_s1))[0]
        assert dec_s1.result is not None and dec_s1.result.prompt_logprobs is not None

        # 2. sequence_index=0 chunk 1 records token 100 and aligns prompt_logprobs[-1] to 100.
        chunk1_seq0 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid_a,
                request_id=cid_a,
                result=ZmqStepResult(
                    sequence_index=0,
                    is_final=False,
                    is_request_done=False,
                    output_token_ids=[[100]],
                ),
            ),
            LogProbsResult(prompt=plp_seq0),
            None,
        )
        assert (
            worker_bridge.worker_publish_responses(worker_a, [chunk1_seq0], mode="strict") is True
        )
        assert worker_bridge._CLIENT_FIRST_GEN_TOKEN[(key_a, cid_a)] == 100
        assert (key_a, cid_a, 0) in worker_bridge._CLIENT_PROMPT_LP_SENT
        _, _, payload_s0 = unpack_raw_frame(q_a.sent[-1], key)
        dec_s0 = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload_s0))[0]
        assert dec_s0.result is not None and dec_s0.result.prompt_logprobs is not None
        assert 100 in dec_s0.result.prompt_logprobs["entries"][1]
        assert dec_s0.result.prompt_logprobs["entries"][1][100].rank == 4

        # 3. Chunk 2 of seq 0 (no perf) and seq 1 (with perf) both drop redundant prompt_logprobs,
        #    while preserving request_perf_metrics on seq 1.
        chunk2_seq0 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid_a,
                request_id=cid_a,
                result=ZmqStepResult(
                    sequence_index=0,
                    is_final=False,
                    is_request_done=False,
                    output_token_ids=[[10]],
                ),
            ),
            LogProbsResult(prompt=plp_seq0),
            None,
        )
        chunk2_seq1 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid_a,
                request_id=cid_a,
                result=ZmqStepResult(
                    sequence_index=1,
                    is_final=False,
                    is_request_done=False,
                    output_token_ids=[[20]],
                    finish_reasons=[ZmqFinishReason.END_ID],
                ),
            ),
            LogProbsResult(prompt=plp_seq0),
            {
                RequestEventTiming.ARRIVAL_TIME: 10.0,
                RequestEventTiming.FIRST_SCHEDULED_TIME: 10.01,
                RequestEventTiming.FIRST_TOKEN_TIME: 10.02,
                RequestEventTiming.LAST_TOKEN_TIME: 10.05,
            },
        )
        assert (
            worker_bridge.worker_publish_responses(
                worker_a, [chunk2_seq0, chunk2_seq1], mode="strict"
            )
            is True
        )
        _, _, payload_c2 = unpack_raw_frame(q_a.sent[-1], key)
        dec_c2 = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload_c2))
        assert len(dec_c2) == 2
        assert dec_c2[0].result is not None and dec_c2[0].result.prompt_logprobs is None
        assert dec_c2[1].result is not None and dec_c2[1].result.prompt_logprobs is None
        assert dec_c2[1].result.request_perf_metrics is not None

        # 4. Single-sequence streaming chunk 2 unwraps ResponseWrapper without deserializing _result.
        chunk1_b = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid_b,
                request_id=cid_b,
                result=ZmqStepResult(
                    is_final=False, is_request_done=False, output_token_ids=[[100]]
                ),
            ),
            LogProbsResult(prompt=plp_seq0),
            None,
        )
        assert worker_bridge.worker_publish_responses(worker_b, [chunk1_b], mode="strict") is True
        key_b = worker_bridge._worker_state_key(worker_b, create=False)
        assert (key_b, cid_b, 0) in worker_bridge._CLIENT_PROMPT_LP_SENT

        seen_before_encode: list[tuple[object, bool]] = []
        orig_encode = worker_bridge.encode_step_responses_bytes

        def _spy_encode(rsps: list[object], **kwargs: object) -> bytes:
            for item in rsps:
                res_obj = getattr(item, "result", None)
                seen_before_encode.append(
                    (item, isinstance(getattr(res_obj, "_result", None), bytes))
                )
            return orig_encode(rsps, **kwargs)

        monkeypatch.setattr(worker_bridge, "encode_step_responses_bytes", _spy_encode)

        class _LazyChunk2Result:
            def __init__(self) -> None:
                self._result: bytes | object = b"raw-cpp-bytes"
                self.is_final = False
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
                self._result = types.SimpleNamespace(
                    output_token_ids=[[11]],
                    finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                    sequence_index=0,
                    decoding_iter=2,
                    avg_decoded_tokens_per_iter=1.0,
                    context_phase_params=None,
                    request_perf_metrics=None,
                )

            def __getattr__(self, item: str) -> object:
                return getattr(self._result, item)

        @dataclasses.dataclass
        class _LazyChunk2Rsp:
            client_id: int = cid_b
            request_id: int = cid_b
            error_msg: Optional[str] = None
            result: _LazyChunk2Result = dataclasses.field(default_factory=_LazyChunk2Result)

            def has_error(self) -> bool:
                return self.error_msg is not None

        inner_b2 = _LazyChunk2Rsp()
        chunk2_b = ResponseWrapper(inner_b2, LogProbsResult(prompt=plp_seq0), None)
        assert worker_bridge.worker_publish_responses(worker_b, [chunk2_b], mode="strict") is True
        assert seen_before_encode == [(inner_b2, True)]

        # 5. Final chunk cleans up both _CLIENT_FIRST_GEN_TOKEN and _CLIENT_PROMPT_LP_SENT.
        final_a = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid_a,
                request_id=cid_a,
                result=ZmqStepResult(
                    sequence_index=0,
                    is_final=True,
                    is_request_done=True,
                    output_token_ids=[[2]],
                    finish_reasons=[ZmqFinishReason.END_ID],
                ),
            ),
            LogProbsResult(prompt=plp_seq0),
            None,
        )
        assert worker_bridge.worker_publish_responses(worker_a, [final_a], mode="strict") is True
        assert (key_a, cid_a) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN
        assert not any(
            k[0] == key_a and k[1] == cid_a for k in worker_bridge._CLIENT_PROMPT_LP_SENT
        )
        # worker_b state stays intact until worker_b is reset.
        assert (key_b, cid_b, 0) in worker_bridge._CLIENT_PROMPT_LP_SENT
        worker_bridge.reset_worker_wire_state(worker_b)
        assert (key_b, cid_b, 0) not in worker_bridge._CLIENT_PROMPT_LP_SENT
    finally:
        worker_bridge.reset_worker_wire_state()


def test_worker_publish_packed_responses_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    """PackedResponses triggers pickle fallback in auto mode and StrictProtoWireError in strict mode."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.utils import PackedResponses
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    cap_q = _CapQueue(key)
    wrap_calls: list[object] = []

    def _recording_wrap(_w: object, r: object) -> object:
        wrap_calls.append(r)
        return r

    monkeypatch.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
    monkeypatch.setattr(base_worker, "_maybe_wrap_response", _recording_wrap)

    worker = _fake_worker(result_queue=cap_q, _results={930: object()})
    normal_rsp = ZmqStepResponse(
        client_id=930,
        request_id=930,
        result=ZmqStepResult(is_final=True, is_request_done=True, output_token_ids=[[7]]),
    )
    packed_rsp = PackedResponses([931, 932], b"pickled-packed-batch")

    assert worker_bridge._unsupported_response_reason(worker, packed_rsp) is not None

    worker_bridge.reset_global_wire_stats()
    try:
        assert (
            worker_bridge.worker_publish_responses(worker, [normal_rsp, packed_rsp], mode="auto")
            is False
        )
        assert worker_bridge.get_global_wire_stats()["pickle_fallbacks"] == 1
        assert cap_q.sent == []
        assert wrap_calls == []
        assert worker.popped == []

        with pytest.raises(StrictProtoWireError, match="PackedResponses"):
            worker_bridge.worker_publish_responses(worker, [normal_rsp, packed_rsp], mode="strict")
        assert cap_q.sent == []
        assert wrap_calls == []
        assert worker.popped == []
    finally:
        worker_bridge.reset_global_wire_stats()


def test_worker_publish_unsupported_tensor_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unsupported tensor dtype falls back in auto before mutating state and fails only that request in strict."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    try:
        import torch

        bad_tensor: object = torch.zeros((2,), dtype=torch.complex64)
    except ImportError:
        bad_tensor = types.SimpleNamespace(dtype="torch.complex64")

    key = os.urandom(32)
    cap_q = _CapQueue(key)
    wrap_calls: list[object] = []
    aborted: list[int] = []
    refused: set[int] = set()

    def _recording_wrap(_w: object, r: object) -> object:
        wrap_calls.append(r)
        return r

    monkeypatch.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
    monkeypatch.setattr(base_worker, "_maybe_wrap_response", _recording_wrap)

    good_rsp = ZmqStepResponse(
        client_id=940,
        request_id=940,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[11]],
            finish_reasons=[ZmqFinishReason.END_ID],
        ),
    )
    bad_rsp = ZmqStepResponse(
        client_id=941,
        request_id=941,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[12]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            additional_generation_outputs={"fft": bad_tensor},
        ),
    )
    worker = _fake_worker(
        result_queue=cap_q,
        _results={940: object(), 941: object()},
        _refused_client_ids=refused,
        abort_request=aborted.append,
    )

    worker_bridge.reset_global_wire_stats()
    try:
        # auto mode: pre-validation detects complex64 before _maybe_wrap_response or _pop_result.
        assert (
            worker_bridge.worker_publish_responses(worker, [good_rsp, bad_rsp], mode="auto")
            is False
        )
        assert worker_bridge.get_global_wire_stats()["pickle_fallbacks"] == 1
        assert cap_q.sent == []
        assert wrap_calls == []
        assert worker.popped == []
        assert refused == set()
        assert aborted == []

        # strict mode: bad request fails with ErrorResponse & abort; good request still publishes.
        assert (
            worker_bridge.worker_publish_responses(worker, [good_rsp, bad_rsp], mode="strict")
            is True
        )
        assert len(cap_q.sent) == 1
        assert refused == {941}
        assert aborted == [941]
        decoded = proxy_decode_raw_frame(cap_q.sent[0], key)
        assert decoded is not None and len(decoded) == 2
        assert isinstance(decoded[0], ZmqStepResponse) and decoded[0].client_id == 940
        assert isinstance(decoded[1], ErrorResponse) and decoded[1].client_id == 941
        assert "complex64" in str(decoded[1].error_msg)
    finally:
        worker_bridge.reset_global_wire_stats()


def test_worker_decode_malformed_shm_name_isolates_error() -> None:
    """Malformed ShmLocation(name='../bad') returns ErrorResponse and still unlinks valid sibling SHM."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        _decode_and_reconstruct_or_error,
        worker_decode_raw_frame,
    )

    with pytest.raises(ValueError, match="invalid shared memory segment name"):
        wc._shm_path_for_name("trtllm_se_valid\n")

    key = os.urandom(32)
    live_loc = wc.write_shm_bytes(b"\x00" * 16)
    live_path = wc._shm_path_for_name(live_loc.name)
    assert live_path.exists()

    bad_req = pb.request_pb2.Request(handle=950, request_id="bad-shm-name", prompt_tokens=[1, 2])
    bad_req.stop.max_tokens = 4
    bad_req.mm.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    mi_bad = bad_req.mm.model_inputs.add(path="image.bad_path")
    mi_bad.tensor.dtype = pb.common_pb2.DTYPE_F32
    mi_bad.tensor.shape.extend([2])
    mi_bad.tensor.shm.name = "../bad"
    mi_bad.tensor.shm.offset = 0
    mi_bad.tensor.shm.size = 8

    mi_live = bad_req.mm.model_inputs.add(path="image.live_sibling")
    mi_live.tensor.dtype = pb.common_pb2.DTYPE_F32
    mi_live.tensor.shape.extend([4])
    mi_live.tensor.shm.CopyFrom(live_loc)

    try:
        direct_out = _decode_and_reconstruct_or_error(bad_req, worker=None)
        assert isinstance(direct_out, ErrorResponse)
        assert direct_out.client_id == 950
        assert not live_path.exists()

        good_cmsg = encode_generation_requests([_real_generation_request(client_id=951)])
        valid_proto = pb.request_pb2.Request()
        valid_proto.CopyFrom(good_cmsg.submit_batch.requests[0])
        del good_cmsg.submit_batch.requests[:]
        good_cmsg.submit_batch.requests.extend([bad_req, valid_proto])
        raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, good_cmsg.SerializeToString(), key)
        rebuilt = worker_decode_raw_frame(raw, key)
        assert len(rebuilt) == 2
        assert isinstance(rebuilt[0], ErrorResponse) and rebuilt[0].client_id == 950
        assert isinstance(rebuilt[1], GenerationRequest) and rebuilt[1].id == 951
    finally:
        if live_path.exists():
            live_path.unlink()


def test_unknown_named_logits_processor_rejected() -> None:
    """Unknown named logits_processors fail reconstruction instead of being silently ignored."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        _build_native_sampling_params,
        _decode_and_reconstruct_or_error,
        worker_decode_raw_frame,
    )

    key = os.urandom(32)
    bad_req = pb.request_pb2.Request(handle=960, request_id="unknown-lp", prompt_tokens=[1, 2])
    bad_req.stop.max_tokens = 4
    bad_req.logits_processors.extend(["unknown_proc"])

    mixed_req = pb.request_pb2.Request(handle=961, request_id="mixed-lp", prompt_tokens=[1, 2])
    mixed_req.stop.max_tokens = 4
    mixed_req.logits_processors.extend(["default_batched", "unknown_proc"])

    good_req = pb.request_pb2.Request(handle=962, request_id="batched-lp", prompt_tokens=[1, 2])
    good_req.stop.max_tokens = 4
    good_req.logits_processors.extend(["default_batched"])

    cmsg = pb.session_pb2.ClientMessage(
        submit_batch=pb.session_pb2.SubmitBatch(requests=[bad_req, mixed_req, good_req])
    )
    decoded = decode_submit_batch(cmsg)
    with pytest.raises(StrictProtoWireError, match="unknown_proc"):
        _build_native_sampling_params(decoded[0])
    with pytest.raises(StrictProtoWireError, match="unknown_proc"):
        _build_native_sampling_params(decoded[1])
    sp_good = _build_native_sampling_params(decoded[2])
    assert sp_good.apply_batched_logits_processor is True

    direct_err = _decode_and_reconstruct_or_error(bad_req, worker=None)
    assert isinstance(direct_err, ErrorResponse) and direct_err.client_id == 960
    assert "unknown_proc" in str(direct_err.error_msg)

    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cmsg.SerializeToString(), key)
    rebuilt = worker_decode_raw_frame(raw, key)
    assert len(rebuilt) == 3
    assert isinstance(rebuilt[0], ErrorResponse) and rebuilt[0].client_id == 960
    assert isinstance(rebuilt[1], ErrorResponse) and rebuilt[1].client_id == 961
    assert isinstance(rebuilt[2], GenerationRequest) and rebuilt[2].id == 962
    assert rebuilt[2].sampling_params.apply_batched_logits_processor is True


def test_dump_wire_stats_invalid_mode_env_does_not_raise(
    monkeypatch: pytest.MonkeyPatch, tmp_path: os.PathLike[str]
) -> None:
    """dump_wire_stats_if_configured must not raise when TLLM_ENGINE_PROTO_MODE is invalid."""
    import json
    from pathlib import Path

    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        STATS_PATH_ENV,
        dump_wire_stats_if_configured,
    )

    stats_file = Path(tmp_path) / "wire_stats.jsonl"
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "bogus")
    monkeypatch.setenv(STATS_PATH_ENV, str(stats_file))

    dump_wire_stats_if_configured()

    lines = [line for line in stats_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["mode"] == "bogus"
    assert record["pid"] == os.getpid()


def test_streaming_ctx_chunk_stats_without_first_row_flag() -> None:
    """Non-final streaming chunk with ctx_chunks counters preserves them even without ROW_FLAG_FIRST_ROW."""
    if not hasattr(pb.output_pb2, "ContextChunkStats"):
        pytest.skip("ContextChunkStats not present in generated protobuf bindings")

    rsp = ZmqStepResponse(
        client_id=970,
        request_id=970,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[41]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            row_flags=0,
            ctx_computed_tokens=64,
            ctx_first_begin=32,
            ctx_num_chunks=2,
        ),
    )
    dec = decode_step_frame(encode_step_responses([rsp], frame_seq=1))[0]
    assert dec.result is not None
    assert dec.result.ctx_computed_tokens == 64
    assert dec.result.ctx_first_begin == 32
    assert dec.result.ctx_num_chunks == 2


def test_perf_metrics_iter_and_zero_delta_first_token_roundtrip() -> None:
    """Timing round-trip preserves iter > last_iter and zero-delta first_token_time when first_iter > 0."""
    import datetime

    from tensorrt_llm.executor.zmq_wire.codec import _decode_timing, _encode_timing
    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        _build_native_perf_metrics,
        _timing_dict_to_event_metrics,
    )
    from tensorrt_llm.metrics.enums import RequestEventTiming

    arr_s = 100.0
    streaming_perf = types.SimpleNamespace(
        timing_metrics=types.SimpleNamespace(
            arrival_time=datetime.timedelta(seconds=arr_s),
            first_scheduled_time=datetime.timedelta(seconds=arr_s),
            first_token_time=datetime.timedelta(seconds=arr_s),
            last_token_time=datetime.timedelta(0),
        ),
        kv_cache_metrics=None,
        first_iter=1,
        last_iter=1,
        iter=5,
    )
    encoded_stream = _encode_timing(streaming_perf)
    assert isinstance(encoded_stream, pb.output_pb2.RequestTiming)
    assert encoded_stream.first_iter == 1
    assert encoded_stream.last_iter == 5
    assert encoded_stream.HasField("first_scheduled_us")
    assert encoded_stream.first_scheduled_us == 0
    assert encoded_stream.HasField("first_token_us")
    assert encoded_stream.first_token_us == 0
    assert not encoded_stream.HasField("last_token_us")

    decoded_stream = _decode_timing(encoded_stream)
    assert decoded_stream["first_scheduled_us"] == 0
    assert decoded_stream["first_token_us"] == 0
    assert "last_token_us" not in decoded_stream
    rpm_stream = _build_native_perf_metrics(decoded_stream)
    assert rpm_stream.iter == 5
    assert rpm_stream.first_iter == 1
    assert rpm_stream.last_iter == 0
    assert rpm_stream.timing_metrics.arrival_time == datetime.timedelta(seconds=arr_s)
    assert rpm_stream.timing_metrics.first_token_time == datetime.timedelta(seconds=arr_s)
    assert rpm_stream.timing_metrics.last_token_time == datetime.timedelta(0)

    ev_stream = _timing_dict_to_event_metrics(decoded_stream)
    assert ev_stream[RequestEventTiming.FIRST_TOKEN_TIME] == pytest.approx(arr_s)
    assert ev_stream[RequestEventTiming.LAST_TOKEN_TIME] == 0.0

    # Final response with last_token_time > arrival_time preserves iter == last_iter == 5.
    final_perf = types.SimpleNamespace(
        timing_metrics=types.SimpleNamespace(
            arrival_time=datetime.timedelta(seconds=arr_s),
            first_scheduled_time=datetime.timedelta(seconds=arr_s),
            first_token_time=datetime.timedelta(seconds=arr_s),
            last_token_time=datetime.timedelta(seconds=arr_s + 0.25),
        ),
        kv_cache_metrics=None,
        first_iter=1,
        last_iter=1,
        iter=5,
    )
    rpm_final = _build_native_perf_metrics(_decode_timing(_encode_timing(final_perf)))
    assert rpm_final.iter == 5
    assert rpm_final.last_iter == 5
    assert rpm_final.timing_metrics.first_token_time == datetime.timedelta(seconds=arr_s)


def test_raw_socket_wrapper_timeout_validation_and_sub_ms_ceil() -> None:
    """ZmqRawSocketWrapper rejects negative recv_frame timeout and rounds sub-ms poll up to 1 ms."""
    import queue as _queue

    key = os.urandom(32)
    _q_cli, q_srv = InMemoryZmqQueue.make_pair()
    inmem_wrapper = ZmqRawSocketWrapper(q_srv, key, mode="strict")
    with pytest.raises(ValueError, match="timeout"):
        inmem_wrapper.recv_frame(timeout=-0.1)

    class _MockRawSocket:
        def __init__(self) -> None:
            self.poll_timeouts: list[int] = []

        def poll(self, timeout: int = 0) -> int:
            self.poll_timeouts.append(timeout)
            return 0

        def send(self, _data: bytes, flags: int = 0) -> None:
            del flags

        def send_multipart(self, _parts: list[bytes], flags: int = 0) -> None:
            del flags

        def recv(self, flags: int = 0) -> bytes:
            del flags
            return b""

        def recv_multipart(self, flags: int = 0) -> list[bytes]:
            del flags
            return []

    raw_sock = _MockRawSocket()
    sock_wrapper = ZmqRawSocketWrapper(raw_sock, key, mode="strict", is_router=False)
    with pytest.raises(ValueError, match="timeout"):
        sock_wrapper.recv_frame(timeout=-0.1)

    assert sock_wrapper.poll(0.0005) is False
    assert sock_wrapper.poll(0.0) is False
    assert sock_wrapper.poll(-1.0) is False
    with pytest.raises(_queue.Empty):
        sock_wrapper.recv_frame(timeout=0.0005)
    assert raw_sock.poll_timeouts == [1, 0, -1, 1]


def test_encode_generation_requests_duplicate_handle_with_prebuilt_proto() -> None:
    """Mixed prebuilt Request proto + GenerationRequest rejects duplicate handles in either order."""
    prebuilt_7 = pb.request_pb2.Request(handle=7, request_id="pb-7", prompt_tokens=[1, 2])
    prebuilt_7.stop.max_tokens = 4
    gen_7 = _real_generation_request(client_id=7)
    gen_8 = _real_generation_request(client_id=8)

    with pytest.raises(ValueError, match="Duplicate handle 7"):
        encode_generation_requests([prebuilt_7, gen_7], strict=True)
    with pytest.raises(ValueError, match="Duplicate handle 7"):
        encode_generation_requests([gen_7, prebuilt_7], strict=True)

    ok_cmsg = encode_generation_requests([prebuilt_7, gen_8], strict=True)
    assert [int(r.handle) for r in ok_cmsg.submit_batch.requests] == [7, 8]


def test_prompt_logprobs_topk_offsets_validation_and_mixed_scalar_dict() -> None:
    """decode_prompt_logprobs validates monotonic topk_offsets/trailing data and preserves mixed scalar+dict."""
    # Non-monotonic topk_offsets [0, 2, 1] must raise ValueError.
    bad_nonmono = pb.output_pb2.PromptLogprobs(
        start=0,
        count=2,
        ids=wc._pack_array("i", [10, 20]),
        sampled=wc._pack_array("f", [-0.5, -0.8]),
        topk_offsets=wc._pack_array("I", [0, 2, 1]),
        topk_ids=wc._pack_array("i", [10]),
        topk_logprobs=wc._pack_array("f", [-0.5]),
    )
    with pytest.raises(ValueError, match="not monotonic"):
        decode_prompt_logprobs(bad_nonmono)

    # Trailing topk_ids when terminal offset is 0 must raise ValueError.
    bad_trailing = pb.output_pb2.PromptLogprobs(
        start=0,
        count=2,
        ids=wc._pack_array("i", [10, 20]),
        sampled=wc._pack_array("f", [-0.5, -0.8]),
        topk_offsets=wc._pack_array("I", [0, 0, 0]),
        topk_ids=wc._pack_array("i", [10]),
        topk_logprobs=wc._pack_array("f", [-0.5]),
    )
    with pytest.raises(ValueError, match="topk_ids"):
        decode_prompt_logprobs(bad_trailing)

    # Valid [0, 1, 1] offsets decode cleanly: entry 0 has top-k dict, entry 1 has rank=0 scalar float.
    valid_mixed_msg = pb.output_pb2.PromptLogprobs(
        start=0,
        count=2,
        ids=wc._pack_array("i", [10, 20]),
        sampled=wc._pack_array("f", [-0.5, -0.8]),
        rank=wc._pack_array("I", [1, 0]),
        topk_offsets=wc._pack_array("I", [0, 1, 1]),
        topk_ids=wc._pack_array("i", [10]),
        topk_logprobs=wc._pack_array("f", [-0.5]),
    )
    dec_valid = decode_prompt_logprobs(valid_mixed_msg)
    entries_valid = dec_valid["entries"]
    assert isinstance(entries_valid, list) and len(entries_valid) == 2
    assert isinstance(entries_valid[0], dict)
    assert entries_valid[0][10].rank == 1
    assert entries_valid[0][10].logprob == pytest.approx(-0.5)
    assert isinstance(entries_valid[1], float)
    assert entries_valid[1] == pytest.approx(-0.8)

    # Round-trip mixed scalar float + top-k dict preserves exact entry types.
    mixed_entries = [
        -1.25,
        {20: ZmqLogprob(-0.2, 1), 21: ZmqLogprob(-0.9, 2)},
    ]
    enc_mixed = encode_prompt_logprobs(mixed_entries, [10, 20])
    dec_mixed = decode_prompt_logprobs(enc_mixed)
    rt_entries = dec_mixed["entries"]
    assert isinstance(rt_entries, list) and len(rt_entries) == 2
    assert isinstance(rt_entries[0], float)
    assert rt_entries[0] == pytest.approx(-1.25)
    assert isinstance(rt_entries[1], dict)
    assert rt_entries[1][20].rank == 1 and rt_entries[1][20].logprob == pytest.approx(-0.2)
    assert rt_entries[1][21].rank == 2 and rt_entries[1][21].logprob == pytest.approx(-0.9)


def test_failed_encode_rolls_back_only_new_blob_store_shm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed encode with LocalBlobStore rolls back newly written SHM while keeping preexisting SHM."""
    store = LocalBlobStore()
    session_id = 42
    handle = 980
    pre_loc = wc.write_shm_bytes(b"preexisting-shm-data")
    pre_path = wc._shm_path_for_name(pre_loc.name)
    store.track_shm(session_id, handle, pre_loc)

    created_new: list[Path] = []
    orig_write = wc.write_shm_bytes

    def _recording_write(data: bytes | bytearray | memoryview) -> object:
        loc = orig_write(data)
        created_new.append(wc._shm_path_for_name(loc.name))
        return loc

    monkeypatch.setattr(wc, "write_shm_bytes", _recording_write)

    req = _MockGenerationRequest(
        id=handle,
        prompt_token_ids=[1, 2, 3],
        sampling_params=_MockSamplingParams(),
        multimodal_params={
            "multimodal_data": {
                "image": {
                    "pixel_values": _make_f32_tensor((2, 4), [float(i) for i in range(8)]),
                }
            }
        },
    )
    req_fail = _MockGenerationRequest(
        id=handle + 1,
        prompt_token_ids=[1, 2, 3],
        sampling_params=_MockSamplingParams(),
        multimodal_params={"multimodal_data": {"image": {"bad_object": object()}}},
    )
    try:
        with pytest.raises(TypeError):
            encode_generation_requests(
                [req, req_fail],
                blob_store=store,
                session_id=session_id,
                delivery_pref=(pb.common_pb2.TENSOR_DELIVERY_SHM,),
                max_inline_bytes=0,
                strict=False,
            )
        assert len(created_new) >= 1
        assert all(not p.exists() for p in created_new)
        assert pre_path.exists()
        tracked = store._shm_by_handle.get((session_id, handle), [])
        assert [loc.name for loc in tracked] == [pre_loc.name]
    finally:
        store.release(session_id=session_id, handles=[handle])
        if pre_path.exists():
            pre_path.unlink()


def test_encode_guided_decoding_empty_json_schema_and_none_fallback() -> None:
    """Empty dict json_schema encodes as '{}' while json_schema=None falls through to regex."""
    from tensorrt_llm.executor.zmq_wire.codec import _encode_guided_decoding

    msg_map = _encode_guided_decoding({"json_schema": {}})
    assert msg_map is not None
    assert msg_map.WhichOneof("kind") == "json_schema"
    assert msg_map.json_schema == "{}"

    msg_attr = _encode_guided_decoding(types.SimpleNamespace(json_schema={}))
    assert msg_attr is not None
    assert msg_attr.WhichOneof("kind") == "json_schema"
    assert msg_attr.json_schema == "{}"

    msg_regex = _encode_guided_decoding({"json_schema": None, "regex": "[a-z]+"})
    assert msg_regex is not None
    assert msg_regex.WhichOneof("kind") == "regex"
    assert msg_regex.regex == "[a-z]+"


def test_decode_profile_control_payload_requires_matching_command_and_sub_tag() -> None:
    """decode_profile_control_payload accepts matching pairs and rejects mismatched command/sub_tag."""
    import json

    from tensorrt_llm.executor.request import StartProfileRequest, StopProfileRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        decode_profile_control_payload,
        encode_profile_control_payload,
    )

    start_sub, start_payload = encode_profile_control_payload(
        StartProfileRequest(output_dir="/tmp/p", start_step=2, num_steps=4, activities=["cpu"])
    )
    assert start_sub == 1
    dec_start = decode_profile_control_payload(start_sub, start_payload)
    assert isinstance(dec_start, StartProfileRequest)
    assert dec_start.output_dir == "/tmp/p"
    assert dec_start.start_step == 2
    assert dec_start.num_steps == 4
    assert dec_start.activities == ["cpu"]

    bad_sub, bad_payload = encode_profile_control_payload(
        StartProfileRequest(
            with_stack=object(),  # type: ignore[arg-type]
            record_shapes=b"no",  # type: ignore[arg-type]
            profile_memory=object(),  # type: ignore[arg-type]
            profile_prefix=b"x",  # type: ignore[arg-type]
        )
    )
    assert bad_sub == 1
    dec_bad = decode_profile_control_payload(bad_sub, bad_payload)
    assert isinstance(dec_bad, StartProfileRequest)
    assert dec_bad.with_stack == 0
    assert dec_bad.record_shapes == 0
    assert dec_bad.profile_memory == 0
    assert dec_bad.profile_prefix == 0

    stop_sub, stop_payload = encode_profile_control_payload(StopProfileRequest())
    assert stop_sub == 2
    dec_stop = decode_profile_control_payload(stop_sub, stop_payload)
    assert isinstance(dec_stop, StopProfileRequest)

    # AdminRequest(get_memory_report=...) paired with sub_tag=1 must raise StrictProtoWireError.
    mem_admin = pb.control_pb2.AdminRequest(
        get_memory_report=pb.control_pb2.GetMemoryReportCommand()
    )
    mem_payload = json.dumps({"admin_req_hex": mem_admin.SerializeToString().hex()}).encode("utf-8")
    with pytest.raises(StrictProtoWireError):
        decode_profile_control_payload(1, mem_payload)

    # start_profile paired with sub_tag=2 must raise StrictProtoWireError.
    with pytest.raises(StrictProtoWireError):
        decode_profile_control_payload(2, start_payload)


def test_is_raw_proto_frame_handles_non_byte_memoryview() -> None:
    """is_raw_proto_frame accepts contiguous non-byte memoryview and rejects short/wrong-magic views."""
    key = os.urandom(32)
    # 6B header + 2B payload + 32B HMAC = 40B (multiple of 4 for uint32 cast('I')).
    raw_frame = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, b"\x01\x02", key)
    assert len(raw_frame) == 40
    mv_u32 = memoryview(bytearray(raw_frame)).cast("I")
    assert is_raw_proto_frame(mv_u32) is True

    # Too short (< 38 bytes) non-byte memoryview must return False.
    short_buf = bytearray(raw_frame[:36])
    assert is_raw_proto_frame(memoryview(short_buf).cast("I")) is False

    # Wrong magic byte must return False.
    bad_magic = bytearray(raw_frame)
    bad_magic[0] = 0x80
    assert is_raw_proto_frame(memoryview(bad_magic).cast("I")) is False


def test_streaming_prompt_logprobs_after_chunk1_pickle_fallback_preserves_first_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunk 2 published over proto after chunk 1 pickle fallback preserves chunk 1's first token."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.result import LogProbsResult, ResponseWrapper

    key = os.urandom(32)
    cap_q = _CapQueue(key)
    cid = 985
    cached_plp = [
        {10: Logprob(-0.2, 1), 99: Logprob(-1.5, 4)},
        {44: Logprob(-2.5, 10), 45: Logprob(-0.1, 1)},
    ]
    # Simulate _compute_pytorch_prompt_logprobs having run during chunk 1 (which fell back to pickle),
    # leaving _cached_prompt_logprobs and _cached_prompt_logprobs_first_token=44 on gen_res while
    # worker_bridge never saw chunk 1.
    gen_res = types.SimpleNamespace(
        _streaming=True,
        sampling_params=_MockSamplingParams(n=1),
        _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 99]),
        _cached_prompt_logprobs=cached_plp,
        _cached_prompt_logprobs_first_token=44,
    )
    worker = _fake_worker(result_queue=cap_q, _results={cid: gen_res})
    monkeypatch.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
    monkeypatch.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)

    worker_bridge.reset_worker_wire_state()
    try:
        chunk2 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid,
                request_id=cid,
                result=ZmqStepResult(
                    sequence_index=0,
                    is_final=True,
                    is_request_done=True,
                    output_token_ids=[[45]],
                    finish_reasons=[ZmqFinishReason.END_ID],
                ),
            ),
            LogProbsResult(prompt=cached_plp),
            None,
        )
        assert worker_bridge.worker_publish_responses(worker, [chunk2], mode="auto") is True
        assert len(cap_q.sent) == 1
        _, _, payload = unpack_raw_frame(cap_q.sent[0], key)
        dec = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload))[0]
        assert dec.result is not None and dec.result.prompt_logprobs is not None
        last_entry = dec.result.prompt_logprobs["entries"][-1]
        assert isinstance(last_entry, dict)
        assert 44 in last_entry
        assert last_entry[44].rank == 10
        assert last_entry[44].logprob == pytest.approx(-2.5)
    finally:
        worker_bridge._PUBLISH_HELPERS = None
        worker_bridge.reset_worker_wire_state()


def test_proxy_send_request_request_sender_shm_cleanup_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """proxy_send_request with _RequestSender cleans SHM on closed drop/async failure, not on success."""
    import queue as _queue

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.llmapi.engine_client.proxy import _RequestSender
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    created_paths: list[Path] = []
    orig_write = wc.write_shm_bytes

    def _recording_write(data: bytes | bytearray | memoryview) -> object:
        loc = orig_write(data)
        created_paths.append(wc._shm_path_for_name(loc.name))
        return loc

    monkeypatch.setattr(wc, "write_shm_bytes", _recording_write)

    # Large tensor (> 256 KiB default max_inline_bytes) forces SHM delivery through proxy_send_request.
    large_raw = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1024, 128),
        data=b"\x00" * (1024 * 128 * 4),
    )

    def _make_large_req(cid: int) -> GenerationRequest:
        return GenerationRequest(
            [1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
            multimodal_params=MultimodalParams(
                multimodal_data={"image": {"pixel_values": large_raw}}
            ),
        ).set_id(cid)

    try:
        # Case 1: closed _RequestSender drops frame -> SHM unlinked, returns False.
        closed_q = _CapQueue(key)
        closed_err_q: _queue.Queue[Exception] = _queue.Queue()
        closed_sender = _RequestSender(closed_q, closed_err_q, serve_engine_wire_mode="strict")
        closed_sender.close(timeout=5.0)
        created_paths.clear()
        assert (
            proxy_send_request(
                closed_q,
                _make_large_req(990),
                mode="strict",
                request_sender=closed_sender,
            )
            is False
        )
        assert len(created_paths) >= 1
        assert all(not p.exists() for p in created_paths)

        # Case 2: active _RequestSender whose send_raw raises asynchronously -> SHM unlinked & error recorded.
        class _AsyncFailQueue:
            hmac_key = key

            def send_raw(self, _data: bytes) -> None:
                raise RuntimeError("async transport boom")

        fail_err_q: _queue.Queue[Exception] = _queue.Queue()
        fail_sender = _RequestSender(_AsyncFailQueue(), fail_err_q, serve_engine_wire_mode="strict")
        created_paths.clear()
        assert (
            proxy_send_request(
                _AsyncFailQueue(),
                _make_large_req(991),
                mode="strict",
                request_sender=fail_sender,
            )
            is True
        )
        fail_sender.close(timeout=5.0)
        assert len(created_paths) >= 1
        assert all(not p.exists() for p in created_paths)
        recorded_err = fail_err_q.get_nowait()
        assert isinstance(recorded_err, RuntimeError)
        assert "async transport boom" in str(recorded_err)

        # Case 3: active _RequestSender whose send_raw succeeds -> SHM remains for worker to consume.
        ok_q = _CapQueue(key)
        ok_err_q: _queue.Queue[Exception] = _queue.Queue()
        ok_sender = _RequestSender(ok_q, ok_err_q, serve_engine_wire_mode="strict")
        created_paths.clear()
        assert (
            proxy_send_request(
                ok_q,
                _make_large_req(992),
                mode="strict",
                request_sender=ok_sender,
            )
            is True
        )
        ok_sender.close(timeout=5.0)
        assert ok_err_q.empty()
        assert len(ok_q.sent) == 1
        assert len(created_paths) >= 1
        assert all(p.exists() for p in created_paths)
    finally:
        for p in created_paths:
            if p.exists():
                p.unlink()


def test_shutdown_sentinel_return_multilane_and_proxy_bounded_join(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """send_shutdown_sentinel returns status, multi-lane continues past failures, proxy join is bounded."""
    import threading

    from tensorrt_llm.executor import worker as worker_mod
    from tensorrt_llm.executor.ipc import RawServeEngineFrame
    from tensorrt_llm.executor.utils import WorkerCommIpcAddrs
    from tensorrt_llm.executor.zmq_wire.worker_bridge import send_shutdown_sentinel
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy

    key = os.urandom(32)

    class _NoblockQueue:
        def __init__(self, succeed: bool) -> None:
            self.hmac_key = key
            self._succeed = succeed
            self.sent: list[bytes] = []

        def send_raw_noblock(self, data: bytes, **_kwargs: object) -> bool:
            if self._succeed:
                self.sent.append(data)
                return True
            return False

    q_fail = _NoblockQueue(succeed=False)
    q_ok = _NoblockQueue(succeed=True)
    assert send_shutdown_sentinel(q_fail, strict=True) is False
    assert send_shutdown_sentinel(q_ok, strict=True) is True
    assert len(q_ok.sent) == 1
    tag, _sub, _payload = unpack_raw_frame(q_ok.sent[0], key)
    assert tag == ChannelTag.SHUTDOWN_SENTINEL

    # Multi-lane & single-frontend shutdown in worker_main:
    # (a) partial multi-frontend failure: lane 0 fails, lane 1 succeeds -> lane 1 gets sentinel,
    #     warning is logged, and worker_main exits cleanly without RuntimeError;
    # (b) all-lanes failure in multi-frontend mode -> RuntimeError raised;
    # (c) single-frontend result_queue failure -> RuntimeError raised.
    lane_sent: dict[int, list[bytes]] = {0: [], 1: []}
    sentinel_raw = RawServeEngineFrame(pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, 0, b"", key))
    failing_queue_names: set[str] = {"worker_result_queue_0"}

    class _FakeMultiLaneIpcQueue:
        def __init__(self, *args: object, name: str = "", **kwargs: object) -> None:
            del args, kwargs
            self.name = name
            self.hmac_key = key
            self.queue = self
            self._got_req = False

        def get(self) -> object:
            if not self._got_req:
                self._got_req = True
                return sentinel_raw
            return None

        def notify_with_retry(self, _msg: object) -> bool:
            return True

        def send_raw_noblock(self, data: bytes, **_kwargs: object) -> bool:
            if self.name in failing_queue_names:
                return False
            if self.name == "worker_result_queue_0":
                lane_sent[0].append(data)
            elif self.name == "worker_result_queue_1":
                lane_sent[1].append(data)
            return True

    class _MinimalWorker:
        def __init__(self, **_kwargs: object) -> None:
            self.engine = types.SimpleNamespace()
            self.result_queue: object = None
            self.frontend_result_queues: object = None
            self.proxy_holds_results = False
            self._await_response_helper = types.SimpleNamespace(serve_engine_wire_mode="off")

        def set_result_queue(self, queue: object) -> None:
            self.result_queue = queue

        def set_frontend_result_queues(self, queues: object) -> None:
            self.frontend_result_queues = queues

        def block_subordinates(self) -> None:
            return None

        def __enter__(self) -> "_MinimalWorker":
            return self

        def __exit__(self, _exc_type: object, _exc_val: object, _exc_tb: object) -> bool:
            return False

    class _StubComm:
        def barrier(self) -> None:
            return None

        def allgather(self, value: object) -> list[object]:
            return [value]

    multi_addrs = WorkerCommIpcAddrs(
        request_queue_addr=("inproc://req", key),
        worker_init_status_queue_addr=("inproc://status", key),
        result_queue_addr=("inproc://res0", key),
        frontend_result_queue_addrs=[
            ("inproc://res0", key),
            ("inproc://res1", key),
        ],
    )
    single_addrs = WorkerCommIpcAddrs(
        request_queue_addr=("inproc://req", key),
        worker_init_status_queue_addr=("inproc://status", key),
        result_queue_addr=("inproc://res0", key),
    )
    warnings_logged: list[str] = []

    with monkeypatch.context() as mp:
        mp.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
        mp.setattr(worker_mod, "mpi_comm", lambda: _StubComm())
        mp.setattr(worker_mod, "mpi_rank", lambda: 0)
        mp.setattr(worker_mod, "set_mpi_session_cpp", lambda _comm: None)
        mp.setattr(worker_mod, "IpcQueue", _FakeMultiLaneIpcQueue)
        mp.setattr(worker_mod, "FusedIpcQueue", _FakeMultiLaneIpcQueue)
        mp.setattr(
            worker_mod.logger,
            "warning",
            lambda msg, *_args, **_kw: warnings_logged.append(str(msg)),
        )

        # (a) Partial multi-frontend failure: lane 0 fails, lane 1 succeeds -> clean exit + warning.
        worker_mod.worker_main(
            worker_queues=multi_addrs,
            log_level="error",
            worker_cls=_MinimalWorker,
            ready_signal="READY",
        )
        assert len(lane_sent[1]) == 1
        tag1, sub1, _payload1 = unpack_raw_frame(lane_sent[1][0], key)
        assert tag1 == ChannelTag.SHUTDOWN_SENTINEL and sub1 == 1
        assert any("lane 0" in msg for msg in warnings_logged)

        # (b) All-lanes failure in multi-frontend mode -> RuntimeError raised.
        failing_queue_names.update({"worker_result_queue_0", "worker_result_queue_1"})
        with pytest.raises(RuntimeError, match="lane 0, lane 1"):
            worker_mod.worker_main(
                worker_queues=multi_addrs,
                log_level="error",
                worker_cls=_MinimalWorker,
                ready_signal="READY",
            )

        # (c) Single-frontend result_queue failure -> RuntimeError raised.
        failing_queue_names.clear()
        failing_queue_names.add("worker_result_queue")
        with pytest.raises(RuntimeError, match="result_queue"):
            worker_mod.worker_main(
                worker_queues=single_addrs,
                log_level="error",
                worker_cls=_MinimalWorker,
                ready_signal="READY",
            )

    # Proxy shutdown bounds dispatch_result_thread.join with a finite timeout even when _engine_dead=False.
    join_timeouts: list[float | None] = []
    stop_called: list[bool] = []

    class _StuckDispatchThread:
        def is_alive(self) -> bool:
            return True

        def stop(self) -> None:
            stop_called.append(True)

        def join(self, timeout: float | None = None) -> None:
            join_timeouts.append(timeout)

    class _Closable:
        def close(self) -> None:
            return None

    proxy = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    proxy.workers_started = True
    proxy.doing_shutdown = True
    proxy._engine_dead = False
    proxy.mpi_futures = []
    proxy._error_monitor_thread = threading.Thread()
    proxy.dispatch_result_thread = _StuckDispatchThread()
    proxy._profile_control_executor = None
    proxy.rpc_client = None
    proxy.request_queue = _Closable()
    proxy.worker_init_status_queue = _Closable()
    proxy.result_queue = _Closable()
    proxy._resource_governor_queue = None
    proxy._multi_frontend_ipc_dir = None
    proxy.profile_ack_queue = None
    proxy._serve_engine_wire_mode = "off"
    proxy._wire_session_key = None
    proxy._owns_mpi_session = False
    proxy._handle_background_error = lambda: None

    proxy.shutdown()
    assert stop_called == [True]
    assert join_timeouts == [
        GenerationExecutorProxy._DISPATCH_DRAIN_TIMEOUT_S,
        GenerationExecutorProxy._DISPATCH_STOP_TIMEOUT_S,
    ]
    assert all(timeout is not None and timeout > 0 for timeout in join_timeouts)


def test_streaming_prompt_logprobs_seq1_before_seq0_without_cached_first_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming n=2 seq 1 arriving before seq 0 infers prompt_logprobs[-1] target from last_entry."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.result import LogProbsResult, ResponseWrapper

    key = os.urandom(32)
    cap_q = _CapQueue(key)
    cid = 940
    # gen_res intentionally lacks _cached_prompt_logprobs_first_token.
    gen_res = types.SimpleNamespace(
        _streaming=True,
        sampling_params=_MockSamplingParams(n=2),
        _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 99]),
    )
    worker = _fake_worker(result_queue=cap_q, _results={cid: gen_res})

    monkeypatch.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
    monkeypatch.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)

    # Seq 1's output token (200) is present in last_entry as a top-k candidate (rank 1), while
    # seq 0's first token (100) is the out-of-topk target (rank 4). Without guarding seq_num == 0
    # in codec, toks[0]=200 would mis-align prompt_logprobs[-1] to token 200 instead of 100.
    plp_seq0 = [
        {10: Logprob(-0.1, 1), 99: Logprob(-2.0, 5)},
        {200: Logprob(-0.2, 1), 100: Logprob(-1.5, 4)},
    ]

    worker_bridge.reset_worker_wire_state()
    try:
        chunk1_seq1 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid,
                request_id=cid,
                result=ZmqStepResult(
                    sequence_index=1,
                    is_final=False,
                    is_request_done=False,
                    output_token_ids=[[200]],
                ),
            ),
            LogProbsResult(prompt=plp_seq0),
            None,
        )
        assert worker_bridge.worker_publish_responses(worker, [chunk1_seq1], mode="strict") is True
        worker_key = worker_bridge._worker_state_key(worker, create=False)
        assert (worker_key, cid) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN

        _, _, payload = unpack_raw_frame(cap_q.sent[-1], key)
        dec = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload))[0]
        assert dec.result is not None and dec.result.prompt_logprobs is not None
        assert dec.result.prompt_logprobs["ids"] == [99, 100]
        last_entry = dec.result.prompt_logprobs["entries"][-1]
        assert 100 in last_entry and last_entry[100].rank == 4
        assert 200 in last_entry and last_entry[200].rank == 1
    finally:
        worker_bridge.reset_worker_wire_state()


def test_refuse_unsupported_response_handles_missing_refused_set_and_request_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_unsupported_response_reason tolerates missing _refused_client_ids; done response skips abort."""
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    monkeypatch.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
    monkeypatch.setattr(worker_bridge, "unsupported_result_reason", lambda _res: "unsupported")
    monkeypatch.setattr(worker_bridge, "unsupported_result_tensor_reason", lambda _res: None)

    rsp_done_not_final = ZmqStepResponse(
        client_id=950,
        request_id=950,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=True,
            output_token_ids=[[7]],
            finish_reasons=[ZmqFinishReason.END_ID],
        ),
    )

    # Worker without _refused_client_ids attribute is tolerated by _unsupported_response_reason.
    worker_no_refused = types.SimpleNamespace(_has_background_error=lambda: False)
    assert (
        worker_bridge._unsupported_response_reason(worker_no_refused, rsp_done_not_final)
        == "unsupported"
    )

    # Terminal response with is_request_done=True and is_final=False neither adds to
    # _refused_client_ids nor aborts the request.
    aborted: list[int] = []
    refused_ids: set[int] = set()
    worker_with_refused = types.SimpleNamespace(
        _refused_client_ids=refused_ids,
        _has_background_error=lambda: False,
        abort_request=aborted.append,
    )
    err_rsp = worker_bridge._refuse_unsupported_response(
        worker_with_refused, rsp_done_not_final, "unsupported"
    )
    assert err_rsp.client_id == 950
    assert refused_ids == set()
    assert aborted == []

    # Non-terminal response (is_request_done=False, is_final=False) records refusal and aborts.
    rsp_active = ZmqStepResponse(
        client_id=951,
        request_id=951,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[8]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
        ),
    )
    err_active = worker_bridge._refuse_unsupported_response(
        worker_with_refused, rsp_active, "unsupported"
    )
    assert err_active.client_id == 951
    assert refused_ids == {951}
    assert aborted == [951]

    # Multi-sequence response where one sequence finished (is_final=True) while sibling sequences
    # are still running (is_request_done=False) must still record refusal and abort the request.
    rsp_seq_final_req_active = ZmqStepResponse(
        client_id=952,
        request_id=952,
        result=ZmqStepResult(
            sequence_index=0,
            is_final=True,
            is_request_done=False,
            output_token_ids=[[9]],
            finish_reasons=[ZmqFinishReason.END_ID],
        ),
    )
    err_seq_final = worker_bridge._refuse_unsupported_response(
        worker_with_refused, rsp_seq_final_req_active, "unsupported"
    )
    assert err_seq_final.client_id == 952
    assert refused_ids == {951, 952}
    assert aborted == [951, 952]


def test_worker_publish_responses_rolls_back_frame_seq_on_mid_batch_encode_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-batch encode failure rolls back _WORKER_FRAME_SEQ and _WORKER_ITER_COUNTER cleanly."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    q0 = _CapQueue(key)
    q1 = _CapQueue(key)
    worker = _fake_worker(frontend_result_queues=[q0, q1])

    monkeypatch.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
    monkeypatch.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)

    def _rsp_for_lane(lane: int, local_id: int) -> ZmqStepResponse:
        cid = (lane << FRONTEND_ID_SHIFT) | local_id
        return ZmqStepResponse(
            client_id=cid,
            request_id=cid,
            result=ZmqStepResult(
                is_final=True,
                is_request_done=True,
                output_token_ids=[[11]],
                finish_reasons=[ZmqFinishReason.END_ID],
            ),
        )

    def _last_frame_header(q: _CapQueue) -> tuple[int, int]:
        _, _, payload = unpack_raw_frame(q.sent[-1], key)
        smsg = pb.session_pb2.ServerMessage.FromString(payload)
        return int(smsg.frame.frame_seq), int(smsg.frame.iter_first)

    worker_bridge.reset_worker_wire_state()
    try:
        # First publish succeeds on both lanes: frame_seq=1, iter=1.
        assert (
            worker_bridge.worker_publish_responses(
                worker, [_rsp_for_lane(0, 1), _rsp_for_lane(1, 1)], mode="strict"
            )
            is True
        )
        assert _last_frame_header(q0) == (1, 1)
        assert _last_frame_header(q1) == (1, 1)

        # Second publish fails when encoding lane 1 (after lane 0 encoded): must roll back both
        # and leave unsent client records intact in worker._results.
        cid_l0_fail = (0 << FRONTEND_ID_SHIFT) | 2
        cid_l1_fail = (1 << FRONTEND_ID_SHIFT) | 2
        worker._results = {cid_l0_fail: object(), cid_l1_fail: object()}
        orig_encode = worker_bridge.encode_step_responses_bytes
        calls = 0

        def _fail_second_lane(rsps: list[object], **kwargs: object) -> bytes:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("mid-batch encode boom")
            return orig_encode(rsps, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "encode_step_responses_bytes", _fail_second_lane)
            with pytest.raises(RuntimeError, match="mid-batch encode boom"):
                worker_bridge.worker_publish_responses(
                    worker, [_rsp_for_lane(0, 2), _rsp_for_lane(1, 2)], mode="strict"
                )

        assert len(q0.sent) == 1
        assert len(q1.sent) == 1
        assert worker_bridge._WORKER_FRAME_SEQ == {0: 1, 1: 1}
        assert worker_bridge._WORKER_ITER_COUNTER == 1
        assert cid_l0_fail not in worker.popped
        assert cid_l1_fail not in worker.popped
        assert cid_l0_fail in worker._results and cid_l1_fail in worker._results

        # Next successful publish yields consecutive frame_seq=2 and iter=2 with no gap.
        assert (
            worker_bridge.worker_publish_responses(
                worker, [_rsp_for_lane(0, 3), _rsp_for_lane(1, 3)], mode="strict"
            )
            is True
        )
        assert _last_frame_header(q0) == (2, 2)
        assert _last_frame_header(q1) == (2, 2)
    finally:
        worker_bridge.reset_worker_wire_state()


def test_zero_delta_last_token_timing_distinguishes_final_from_streaming() -> None:
    """Explicit 0us last_token_us means reached at base_s; omitted means unreached (0.0)."""
    import datetime

    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        _build_native_perf_metrics,
        _timing_dict_to_event_metrics,
    )
    from tensorrt_llm.metrics.enums import RequestEventTiming

    base_s = 123.5
    timing_zero_delta: dict[str, object] = {
        "host_accept_ns": int(base_s * 1e9),
        "first_scheduled_us": 0,
        "first_token_us": 0,
        "last_token_us": 0,
        "first_iter": 1,
        "last_iter": 1,
    }

    ev_final = _timing_dict_to_event_metrics(timing_zero_delta, is_final=True)
    assert ev_final[RequestEventTiming.LAST_TOKEN_TIME] == pytest.approx(base_s)
    rpm_final = _build_native_perf_metrics(timing_zero_delta, is_final=True)
    assert rpm_final.timing_metrics.last_token_time == datetime.timedelta(seconds=base_s)
    assert rpm_final.last_iter == 1

    # Omitted last_token_us represents an unreached milestone (e.g. non-final streaming step).
    timing_unreached_last: dict[str, object] = {
        "host_accept_ns": int(base_s * 1e9),
        "first_scheduled_us": 0,
        "first_token_us": 0,
        "first_iter": 1,
        "last_iter": 1,
    }
    ev_stream = _timing_dict_to_event_metrics(timing_unreached_last, is_final=False)
    assert ev_stream[RequestEventTiming.FIRST_SCHEDULED_TIME] == pytest.approx(base_s)
    assert ev_stream[RequestEventTiming.FIRST_TOKEN_TIME] == pytest.approx(base_s)
    assert ev_stream[RequestEventTiming.LAST_TOKEN_TIME] == 0.0
    rpm_stream = _build_native_perf_metrics(timing_unreached_last, is_final=False)
    assert rpm_stream.timing_metrics.first_scheduled_time == datetime.timedelta(seconds=base_s)
    assert rpm_stream.timing_metrics.first_token_time == datetime.timedelta(seconds=base_s)
    assert rpm_stream.timing_metrics.last_token_time == datetime.timedelta(0)
    assert rpm_stream.last_iter == 0


def test_proxy_submit_pops_results_when_request_sender_closed() -> None:
    """proxy.submit pops request.id from _results when closed _request_sender drops the request."""
    import queue as _queue
    import threading

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy, _RequestSender
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    for mode in ("strict", "auto"):
        cap_q = _CapQueue(key)
        err_q: _queue.Queue[Exception] = _queue.Queue()
        sender = _RequestSender(cap_q, err_q, serve_engine_wire_mode=mode)
        sender.close(timeout=5.0)
        assert sender._closed is True

        proxy = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
        proxy.workers_started = False
        proxy._engine_dead = False
        proxy._fatal_error = None
        proxy._results = {}
        proxy.doing_shutdown = False
        proxy._thinking_requests = {}
        proxy._thinking_lock = threading.Lock()
        proxy._last_client_id = 0
        proxy._num_frontends = 1
        proxy._frontend_id = 0
        proxy._wire_session_key = None
        proxy._prompt_tail = None
        proxy.postproc_config = None
        proxy.request_queue = cap_q
        proxy._request_sender = sender
        proxy._serve_engine_wire_mode = mode
        proxy._error_queue = err_q
        proxy.dispatch_result_thread = object()
        proxy._start_dispatch_threads = lambda: None
        # Keep _handle_background_error as a bound method on proxy (GenerationResult wraps it
        # in weakref.WeakMethod, which requires a bound method rather than a bare lambda).
        proxy._handle_background_error = types.MethodType(lambda _self: None, proxy)

        req_direct = GenerationRequest(
            prompt_token_ids=[1, 2, 3], sampling_params=SamplingParams(max_tokens=4)
        )
        req_direct.set_id(77)
        assert proxy._send_request(req_direct) is False

        from tensorrt_llm.executor.utils import EngineDeadError

        req_submit = GenerationRequest(
            prompt_token_ids=[1, 2, 3], sampling_params=SamplingParams(max_tokens=4)
        )
        with pytest.raises(RuntimeError, match="rejected submission during shutdown") as exc_info:
            proxy.submit(req_submit)
        assert not isinstance(exc_info.value, EngineDeadError)
        assert req_submit.id not in proxy._results
        assert proxy._results == {}
        assert cap_q.sent == []

        # When the engine is already marked dead, submit() still raises EngineDeadError.
        proxy._engine_dead = True
        req_dead = GenerationRequest(
            prompt_token_ids=[1, 2, 3], sampling_params=SamplingParams(max_tokens=4)
        )
        with pytest.raises(EngineDeadError):
            proxy.submit(req_dead)
        assert proxy._results == {}


def test_non_streaming_n2_prompt_logprobs_uses_per_sequence_first_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-streaming n=2 uses each sequence's own first output token without polluting shared cache."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.result import LogProbsResult, ResponseWrapper

    key = os.urandom(32)
    monkeypatch.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
    monkeypatch.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)

    # Part 1: Full dict prompt_logprobs (top-k + out-of-top-k target per sequence).
    # Seq 0 generates first token 10; seq 1 generates first token 100 where token 10 is in
    # seq 1's top-k at rank 1 and token 100 is out-of-top-k at rank 3.
    cap_q = _CapQueue(key)
    cid = 960
    gen_res = types.SimpleNamespace(
        _streaming=False,
        sampling_params=_MockSamplingParams(n=2),
        _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 99]),
    )
    worker = _fake_worker(result_queue=cap_q, _results={cid: gen_res})

    plp_seq0 = [
        {5: Logprob(-0.1, 1), 99: Logprob(-1.2, 4)},
        {10: Logprob(-0.2, 1), 20: Logprob(-0.5, 2)},
    ]
    plp_seq1 = [
        {5: Logprob(-0.1, 1), 99: Logprob(-1.2, 4)},
        {10: Logprob(-0.2, 1), 20: Logprob(-0.5, 2), 100: Logprob(-2.4, 3)},
    ]

    worker_bridge.reset_worker_wire_state()
    try:
        rsp_seq0 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid,
                request_id=cid,
                result=ZmqStepResult(
                    sequence_index=0,
                    is_final=True,
                    is_request_done=False,
                    output_token_ids=[[10, 11]],
                    finish_reasons=[ZmqFinishReason.END_ID],
                ),
            ),
            LogProbsResult(prompt=plp_seq0),
            None,
        )
        rsp_seq1 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid,
                request_id=cid,
                result=ZmqStepResult(
                    sequence_index=1,
                    is_final=True,
                    is_request_done=True,
                    output_token_ids=[[100, 101]],
                    finish_reasons=[ZmqFinishReason.END_ID],
                ),
            ),
            LogProbsResult(prompt=plp_seq1),
            None,
        )

        # Publish seq 0 first (not request-done yet) and verify shared cache stays untouched.
        assert worker_bridge.worker_publish_responses(worker, [rsp_seq0], mode="strict") is True
        worker_key = worker_bridge._worker_state_key(worker, create=False)
        assert (worker_key, cid) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN

        _, _, payload0 = unpack_raw_frame(cap_q.sent[-1], key)
        dec0 = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload0))[0]
        assert dec0.result is not None and dec0.result.prompt_logprobs is not None
        assert dec0.result.prompt_logprobs["ids"] == [99, 10]
        last0 = dec0.result.prompt_logprobs["entries"][-1]
        assert last0[10].rank == 1 and math.isclose(last0[10].logprob, -0.2, rel_tol=1e-5)
        assert last0[20].rank == 2 and math.isclose(last0[20].logprob, -0.5, rel_tol=1e-5)

        # Publish seq 1 and verify it resolves against its own first token (100), not seq 0's (10).
        assert worker_bridge.worker_publish_responses(worker, [rsp_seq1], mode="strict") is True
        assert (worker_key, cid) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN

        _, _, payload1 = unpack_raw_frame(cap_q.sent[-1], key)
        dec1 = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload1))[0]
        assert dec1.result is not None and dec1.result.prompt_logprobs is not None
        assert dec1.result.prompt_logprobs["ids"] == [99, 100]
        last1 = dec1.result.prompt_logprobs["entries"][-1]
        assert last1[10].rank == 1 and math.isclose(last1[10].logprob, -0.2, rel_tol=1e-5)
        assert last1[20].rank == 2 and math.isclose(last1[20].logprob, -0.5, rel_tol=1e-5)
        assert last1[100].rank == 3 and math.isclose(last1[100].logprob, -2.4, rel_tol=1e-5)

        # Part 2: prompt_logprobs_simple_format (list[float] scalar entries per sequence),
        # published together in a single batch so both (cid, 0) and (cid, 1) coexist in one call.
        cid_simple = 961
        gen_res_simple = types.SimpleNamespace(
            _streaming=False,
            sampling_params=_MockSamplingParams(n=2),
            _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 99]),
        )
        worker._results[cid_simple] = gen_res_simple
        simple_seq0 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid_simple,
                request_id=cid_simple,
                result=ZmqStepResult(
                    sequence_index=0,
                    is_final=True,
                    is_request_done=False,
                    output_token_ids=[[10]],
                    finish_reasons=[ZmqFinishReason.END_ID],
                ),
            ),
            LogProbsResult(prompt=[-1.1, -0.3]),
            None,
        )
        simple_seq1 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid_simple,
                request_id=cid_simple,
                result=ZmqStepResult(
                    sequence_index=1,
                    is_final=True,
                    is_request_done=True,
                    output_token_ids=[[100]],
                    finish_reasons=[ZmqFinishReason.END_ID],
                ),
            ),
            LogProbsResult(prompt=[-1.1, -2.7]),
            None,
        )
        assert (
            worker_bridge.worker_publish_responses(
                worker, [simple_seq0, simple_seq1], mode="strict"
            )
            is True
        )
        assert (worker_key, cid_simple) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN

        _, _, payload_s = unpack_raw_frame(cap_q.sent[-1], key)
        decs_s = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload_s))
        assert len(decs_s) == 2
        assert decs_s[0].result is not None and decs_s[0].result.prompt_logprobs is not None
        assert decs_s[1].result is not None and decs_s[1].result.prompt_logprobs is not None
        assert decs_s[0].result.prompt_logprobs["ids"] == [99, 10]
        assert math.isclose(decs_s[0].result.prompt_logprobs["entries"][-1], -0.3, rel_tol=1e-5)
        assert decs_s[1].result.prompt_logprobs["ids"] == [99, 100]
        assert math.isclose(decs_s[1].result.prompt_logprobs["entries"][-1], -2.7, rel_tol=1e-5)
    finally:
        worker_bridge.reset_worker_wire_state()


@pytest.mark.skipif(not HAS_PYZMQ, reason="pyzmq not installed")
def test_zeromq_queue_close_before_send_raw_noblock() -> None:
    """ZeroMqQueue.send_raw_noblock() returns False cleanly after close() (before or after setup)."""
    from tensorrt_llm.executor.ipc import ZeroMqQueue

    key = os.urandom(32)
    # 1. Close an unused client queue before setup_lazily() has ever run; subsequent
    #    send_raw_noblock() calls (both timeout_ms and retry paths) must return False cleanly.
    q = ZeroMqQueue(
        ("tcp://127.0.0.1:1", key),
        is_server=False,
        socket_type=_pyzmq.PUSH,
        name="test_close_unused_push",
    )
    q.close()
    assert q.send_raw_noblock(b"x", timeout_ms=50) is False
    assert q.send_raw_noblock(b"x", retry=0) is False

    # 2. Close a queue after setup_lazily() has initialized the socket; subsequent
    #    send_raw_noblock() calls must also return False cleanly (both timeout_ms and retry paths).
    q_init = ZeroMqQueue(
        ("tcp://127.0.0.1:1", key),
        is_server=False,
        socket_type=_pyzmq.PUSH,
        name="test_close_setup_push",
    )
    q_init.setup_lazily()
    q_init.close()
    assert q_init.send_raw_noblock(b"payload", timeout_ms=20) is False
    assert q_init.send_raw_noblock(b"payload", retry=0) is False

    # 3. Socket closed directly (raising ENOTSOCK / ETERM) returns False on both paths.
    q_closed_sock = ZeroMqQueue(
        ("tcp://127.0.0.1:1", key),
        is_server=False,
        socket_type=_pyzmq.PUSH,
        name="test_closed_raw_sock_push",
    )
    try:
        q_closed_sock.setup_lazily()
        q_closed_sock.socket.close()
        assert q_closed_sock.send_raw_noblock(b"payload", timeout_ms=20) is False
        assert q_closed_sock.send_raw_noblock(b"payload", retry=0) is False
    finally:
        q_closed_sock.socket = None
        q_closed_sock.close()


def test_beam_width_array_raises_best_of_and_n_to_max() -> None:
    """beam_width_array widens best_of/n only when beam_width is omitted."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import _build_native_sampling_params
    from tensorrt_llm.sampling_params import SamplingParams

    req = pb.request_pb2.Request(handle=970, request_id="bwa-omitted-bw", prompt_tokens=[1, 2, 3])
    req.sampling.beam_width_array.extend([2, 4])
    req.stop.max_tokens = 8

    cmsg = pb.session_pb2.ClientMessage(submit_batch=pb.session_pb2.SubmitBatch(requests=[req]))
    dreq = decode_submit_batch(cmsg)[0]
    sp = _build_native_sampling_params(dreq)
    assert sp.use_beam_search is True
    assert sp.best_of == 4
    assert sp.n == 4
    assert sp.beam_width_array == [2, 4]

    # When beam_width is carried (e.g. n=2, best_of=2 with beam_width_array=[2, 4]),
    # round-trip preserves best_of=2 and n=2 rather than inflating them to max(bwa).
    sp_in = SamplingParams(
        max_tokens=8,
        use_beam_search=True,
        n=2,
        best_of=2,
        beam_width_array=[2, 4],
    )
    gen_req = GenerationRequest([1, 2, 3], sampling_params=sp_in).set_id(971)
    rt_cmsg = encode_generation_requests([gen_req], strict=True)
    rt_dreq = decode_submit_batch(rt_cmsg)[0]
    rt_sp = _build_native_sampling_params(rt_dreq)
    assert rt_sp.use_beam_search is True
    assert rt_sp.best_of == 2
    assert rt_sp.n == 2
    assert rt_sp.beam_width_array == [2, 4]


def test_prompt_logprobs_simple_format_roundtrip() -> None:
    """SamplingParams(prompt_logprobs=0, prompt_logprobs_simple_format=True) round-trips."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import SamplingParams

    req = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(
            max_tokens=4,
            prompt_logprobs=0,
            prompt_logprobs_simple_format=True,
        ),
    ).set_id(971)
    rebuilt = _send_real_request(req, mode="strict")
    assert isinstance(rebuilt, GenerationRequest)
    assert rebuilt.sampling_params.prompt_logprobs == 0
    assert rebuilt.sampling_params.prompt_logprobs_simple_format is True


def test_worker_publish_empty_by_lane_empty_perf_and_send_seq_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty by_lane skips iter bump, empty perf dict unwraps, and send error rolls back seq."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.result import LogProbsResult, ResponseWrapper

    key = os.urandom(32)
    monkeypatch.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
    monkeypatch.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)

    # 1. All-refused batch produces empty by_lane and must not advance _WORKER_ITER_COUNTER.
    q_ref = _CapQueue(key)
    refused_cid = 972
    worker_ref = _fake_worker(result_queue=q_ref, _refused_client_ids={refused_cid})
    refused_rsp = ZmqStepResponse(
        client_id=refused_cid,
        request_id=refused_cid,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[10]],
            finish_reasons=[ZmqFinishReason.END_ID],
        ),
    )

    worker_bridge.reset_worker_wire_state()
    try:
        assert worker_bridge._WORKER_ITER_COUNTER == 0
        assert (
            worker_bridge.worker_publish_responses(worker_ref, [refused_rsp], mode="strict") is True
        )
        assert worker_bridge._WORKER_ITER_COUNTER == 0
        assert worker_bridge._WORKER_FRAME_SEQ == {}
        assert q_ref.sent == []

        # 2. Empty {} wrapper_perf on streaming chunk 2+ strips ResponseWrapper down to inner_rsp.
        q_perf = _CapQueue(key)
        cid_perf = 973
        gen_res_perf = types.SimpleNamespace(
            _streaming=True,
            sampling_params=_MockSamplingParams(n=1),
            _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 99]),
        )
        worker_perf = _fake_worker(result_queue=q_perf, _results={cid_perf: gen_res_perf})
        plp = [
            {10: Logprob(-0.1, 1), 99: Logprob(-2.0, 5)},
            {10: Logprob(-0.2, 1), 100: Logprob(-1.5, 4)},
        ]
        chunk1 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid_perf,
                request_id=cid_perf,
                result=ZmqStepResult(
                    is_final=False, is_request_done=False, output_token_ids=[[100]]
                ),
            ),
            LogProbsResult(prompt=plp),
            {},
        )
        assert worker_bridge.worker_publish_responses(worker_perf, [chunk1], mode="strict") is True

        seen_chunk2: list[object] = []
        orig_encode = worker_bridge.encode_step_responses_bytes

        def _spy_encode(rsps: list[object], **kwargs: object) -> bytes:
            seen_chunk2.extend(rsps)
            return orig_encode(rsps, **kwargs)

        inner_chunk2 = ZmqStepResponse(
            client_id=cid_perf,
            request_id=cid_perf,
            result=ZmqStepResult(is_final=False, is_request_done=False, output_token_ids=[[101]]),
        )
        chunk2 = ResponseWrapper(inner_chunk2, LogProbsResult(prompt=plp), {})
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "encode_step_responses_bytes", _spy_encode)
            assert (
                worker_bridge.worker_publish_responses(worker_perf, [chunk2], mode="strict") is True
            )
        assert seen_chunk2 == [inner_chunk2]
        assert not isinstance(seen_chunk2[0], ResponseWrapper)

        # 3. Multi-lane send failure on lane 1 rolls back _WORKER_FRAME_SEQ[1] while keeping lane 0.
        worker_bridge.reset_worker_wire_state()
        q0 = _CapQueue(key)

        class _FailingQueue(_CapQueue):
            def __init__(self, hmac_key: bytes) -> None:
                super().__init__(hmac_key)
                self.fail_next = False

            def send_raw(self, raw: bytes) -> None:
                if self.fail_next:
                    self.fail_next = False
                    raise RuntimeError("lane 1 send boom")
                super().send_raw(raw)

        q1 = _FailingQueue(key)
        worker_ml = _fake_worker(frontend_result_queues=[q0, q1])

        def _lane_rsp(lane: int, local_id: int) -> ZmqStepResponse:
            cid = (lane << FRONTEND_ID_SHIFT) | local_id
            return ZmqStepResponse(
                client_id=cid,
                request_id=cid,
                result=ZmqStepResult(
                    is_final=True,
                    is_request_done=True,
                    output_token_ids=[[11]],
                    finish_reasons=[ZmqFinishReason.END_ID],
                ),
            )

        assert (
            worker_bridge.worker_publish_responses(
                worker_ml, [_lane_rsp(0, 1), _lane_rsp(1, 1)], mode="strict"
            )
            is True
        )
        assert worker_bridge._WORKER_FRAME_SEQ == {0: 1, 1: 1}

        q1.fail_next = True
        with pytest.raises(RuntimeError, match="lane 1 send boom"):
            worker_bridge.worker_publish_responses(
                worker_ml, [_lane_rsp(0, 2), _lane_rsp(1, 2)], mode="strict"
            )
        assert len(q0.sent) == 2
        assert len(q1.sent) == 1
        assert worker_bridge._WORKER_FRAME_SEQ == {0: 2, 1: 1}

        # Subsequent publish on lane 1 resumes at frame_seq=2 without a gap.
        assert worker_bridge.worker_publish_responses(worker_ml, [_lane_rsp(1, 3)], mode="strict")
        _, _, payload_l1 = unpack_raw_frame(q1.sent[-1], key)
        smsg_l1 = pb.session_pb2.ServerMessage.FromString(payload_l1)
        assert int(smsg_l1.frame.frame_seq) == 2
    finally:
        worker_bridge.reset_worker_wire_state()


def test_ipc_auto_mode_rejects_malformed_magic_frames_before_pickle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-mode ZeroMqQueue never forwards 0x53-prefixed malformed frames to pickle.loads."""
    import hmac

    from tensorrt_llm.executor import ipc as ipc_mod
    from tensorrt_llm.executor.ipc import ZeroMqQueue

    key = b"k" * 32
    q_auto = ZeroMqQueue.__new__(ZeroMqQueue)
    q_auto.socket = None
    q_auto.context = None
    q_auto.use_hmac_encryption = True
    q_auto.hmac_key = key
    q_auto._serve_engine_wire_enabled = True
    q_auto._serve_engine_wire_strict = False

    def _fail_pickle(_data: bytes) -> object:
        pytest.fail("pickle.loads must not be called for 0x53-prefixed serve_engine frames")

    with monkeypatch.context() as mp:
        mp.setattr(ipc_mod.pickle, "loads", _fail_pickle)

        # (a) Signed frame starting with 0x53 and unknown channel_tag 0xff raises FrameFormatError.
        unknown_tag_body = bytes([FRAME_MAGIC, 0xFF]) + b"\x00" * 10
        unknown_tag_sig = hmac.new(key, unknown_tag_body, hashlib.sha256).digest()
        with pytest.raises(FrameFormatError, match="Unknown serve_engine channel_tag"):
            q_auto._parse_data(unknown_tag_body + unknown_tag_sig)

        # (b) Truncated frame starting with 0x53 (< 38 bytes) raises FrameFormatError.
        truncated_body = bytes([FRAME_MAGIC, int(ChannelTag.CLIENT_MESSAGE)]) + b"\x00" * 3
        truncated_sig = hmac.new(key, truncated_body, hashlib.sha256).digest()
        assert len(truncated_body + truncated_sig) < ipc_mod.SERVE_ENGINE_MIN_FRAME_SIZE
        with pytest.raises(FrameFormatError, match="Truncated serve_engine frame"):
            q_auto._parse_data(truncated_body + truncated_sig)

        # (c) Frame starting with 0x53 and invalid HMAC raises FrameAuthError (also RuntimeError),
        # even when channel_tag is unknown (HMAC checked before tag inspection).
        forged_sig = b"\x00" * 32
        with pytest.raises(FrameAuthError, match="HMAC verification failed") as exc_info:
            q_auto._parse_data(unknown_tag_body + forged_sig)
        assert isinstance(exc_info.value, RuntimeError)


def test_worker_publish_sent_zero_rolls_back_seq_and_cleans_done_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """send_raw_proto returning 0 rolls back seq, skips prompt_lp commit, clears caches, and pops done client."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.result import LogProbsResult, ResponseWrapper

    key = os.urandom(32)
    cid = 981
    q = _CapQueue(key)
    popped: list[int] = []
    gen_res = types.SimpleNamespace(
        _streaming=True,
        sampling_params=_MockSamplingParams(n=1),
        _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 99]),
    )
    worker = _fake_worker(result_queue=q, _results={cid: gen_res})
    worker._pop_result = lambda client_id: popped.append(client_id)

    plp = [
        {10: Logprob(-0.1, 1), 99: Logprob(-2.0, 5)},
        {10: Logprob(-0.2, 1), 100: Logprob(-1.5, 4)},
    ]
    final_streaming_rsp = ResponseWrapper(
        ZmqStepResponse(
            client_id=cid,
            request_id=cid,
            result=ZmqStepResult(
                is_final=True,
                is_request_done=True,
                output_token_ids=[[100]],
                finish_reasons=[ZmqFinishReason.END_ID],
            ),
        ),
        LogProbsResult(prompt=plp),
        None,
    )

    worker_bridge.reset_worker_wire_state()
    try:
        wkey = worker_bridge._worker_state_key(worker)
        worker_bridge._CLIENT_FIRST_GEN_TOKEN[(wkey, cid)] = 100
        worker_bridge._CLIENT_PROMPT_LP_SENT.add((wkey, cid, 0))
        worker_bridge._CLIENT_CTX_CHUNKS_SENT[(wkey, cid)] = (128, 0, 1)
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(worker_bridge, "send_raw_proto", lambda *_a, **_kw: 0)
            assert (
                worker_bridge.worker_publish_responses(worker, [final_streaming_rsp], mode="strict")
                is True
            )

        assert worker_bridge._WORKER_FRAME_SEQ == {}
        assert worker_bridge._CLIENT_PROMPT_LP_SENT == set()
        assert (wkey, cid) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN
        assert (wkey, cid) not in worker_bridge._CLIENT_CTX_CHUNKS_SENT
        assert popped == [cid]
    finally:
        worker_bridge.reset_worker_wire_state()


def test_worker_main_postproc_auto_keeps_response_helper_off_wire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """postproc_worker_config.enabled under auto leaves helper wire mode off and bumps fallback once."""
    from tensorrt_llm.executor import worker as worker_mod
    from tensorrt_llm.executor.utils import PostprocWorkerConfig, WorkerCommIpcAddrs
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    created_workers: list[object] = []
    pool_start_methods: list[str | None] = []

    class _FakeIpcQueue:
        def __init__(self, *args: object, name: str = "", **kwargs: object) -> None:
            del args, kwargs
            self.name = name
            self.hmac_key = key
            self.address = ("inproc://" + (name or "q"), key)
            self.queue = self
            self.puts: list[object] = []

        def get(self) -> object:
            return None

        def put(self, item: object) -> None:
            self.puts.append(item)

        def notify_with_retry(self, _msg: object) -> bool:
            return True

    class _FakePool:
        def __init__(self, max_workers: int, mp_context: object = None) -> None:
            self.max_workers = max_workers
            pool_start_methods.append(
                mp_context.get_start_method() if mp_context is not None else None
            )

        def submit(self, *_args: object, **_kwargs: object) -> object:
            return types.SimpleNamespace()

    class _MinimalPostprocWorker:
        def __init__(self, **_kwargs: object) -> None:
            self.engine = types.SimpleNamespace()
            self.postproc_queues: object = None
            self.proxy_holds_results = False
            self._await_response_helper = types.SimpleNamespace(serve_engine_wire_mode="off")
            created_workers.append(self)

        def set_postproc_queues(self, queues: object) -> None:
            self.postproc_queues = queues

        def block_subordinates(self) -> None:
            return None

        def __enter__(self) -> "_MinimalPostprocWorker":
            return self

        def __exit__(self, _exc_type: object, _exc_val: object, _exc_tb: object) -> bool:
            return False

    class _StubComm:
        def barrier(self) -> None:
            return None

        def allgather(self, value: object) -> list[object]:
            return [value]

    addrs = WorkerCommIpcAddrs(
        request_queue_addr=("inproc://req-pp", key),
        worker_init_status_queue_addr=("inproc://status-pp", key),
        result_queue_addr=("inproc://res-pp", key),
    )
    postproc_cfg = PostprocWorkerConfig(num_postprocess_workers=1)

    worker_bridge.reset_global_wire_stats()
    try:
        with monkeypatch.context() as mp:
            mp.setenv("TLLM_ENGINE_PROTO_MODE", "auto")
            mp.setattr(worker_mod, "mpi_comm", lambda: _StubComm())
            mp.setattr(worker_mod, "mpi_rank", lambda: 0)
            mp.setattr(worker_mod, "set_mpi_session_cpp", lambda _comm: None)
            mp.setattr(worker_mod, "IpcQueue", _FakeIpcQueue)
            mp.setattr(worker_mod, "FusedIpcQueue", _FakeIpcQueue)
            mp.setattr(worker_mod, "ProcessPoolExecutor", _FakePool)
            mp.setattr(
                worker_mod, "gc", types.SimpleNamespace(collect=lambda: 0, disable=lambda: None)
            )

            worker_mod.worker_main(
                worker_queues=addrs,
                log_level="error",
                worker_cls=_MinimalPostprocWorker,
                postproc_worker_config=postproc_cfg,
                ready_signal="READY",
            )
            assert len(created_workers) == 1
            assert created_workers[0]._await_response_helper.serve_engine_wire_mode == "off"
            assert worker_bridge.get_global_wire_stats()["pickle_fallbacks"] == 1
            # The postprocess workers must be forked copies of the worker process.
            assert pool_start_methods == ["fork"]

            # Under strict mode, worker_main now fails fast with StrictProtoWireError before
            # spawning postprocess workers or constructing the worker instance.
            from tensorrt_llm.executor.zmq_wire.transport import StrictProtoWireError

            created_workers.clear()
            mp.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
            with pytest.raises(StrictProtoWireError, match="postprocess workers"):
                worker_mod.worker_main(
                    worker_queues=addrs,
                    log_level="error",
                    worker_cls=_MinimalPostprocWorker,
                    postproc_worker_config=postproc_cfg,
                    ready_signal="READY",
                )
            assert created_workers == []
    finally:
        worker_bridge.reset_global_wire_stats()
        worker_bridge.reset_worker_wire_state()


def test_worker_main_stops_await_response_thread_before_shutdown_sentinel_and_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """worker_main stops and joins await_response_thread before sending sentinel and resetting wire state."""
    import queue as _queue
    import threading
    import time

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor import worker as worker_mod
    from tensorrt_llm.executor.ipc import RawServeEngineFrame
    from tensorrt_llm.executor.utils import WorkerCommIpcAddrs
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.utils import ManagedThread

    key = os.urandom(32)
    events: list[str] = []
    sent_frames: list[bytes] = []
    published_at_least_once = threading.Event()
    req_inbox: _queue.Queue[object] = _queue.Queue()

    class _OrderedIpcQueue:
        def __init__(self, *args: object, name: str = "", **kwargs: object) -> None:
            del args, kwargs
            self.name = name
            self.hmac_key = key
            self.parse_gate: object = None
            self.queue = self

        def get(self) -> object:
            return req_inbox.get(timeout=5.0)

        def send_raw(self, data: bytes) -> None:
            tag, _, _ = unpack_raw_frame(data, key)
            if tag == ChannelTag.SHUTDOWN_SENTINEL:
                events.append("shutdown_sentinel")
            else:
                events.append("response_frame")
            sent_frames.append(data)
            if tag == ChannelTag.SERVER_MESSAGE:
                published_at_least_once.set()

        def send_raw_noblock(self, data: bytes, **_kwargs: object) -> bool:
            self.send_raw(data)
            return True

        def notify_with_retry(self, _msg: object) -> bool:
            return True

    class _StreamingStubEngine:
        def __init__(self) -> None:
            self._step = 0

        def can_enqueue_requests(self) -> bool:
            return True

        def await_responses(self, timeout: object = None) -> list[object]:
            del timeout
            self._step += 1
            time.sleep(0.01)
            return [
                ZmqStepResponse(
                    client_id=990,
                    request_id=990,
                    result=ZmqStepResult(
                        is_final=False,
                        is_request_done=False,
                        output_token_ids=[[self._step]],
                        finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                    ),
                )
            ]

    class _ObservedManagedThread(ManagedThread):
        def stop(self) -> None:
            events.append("thread_stop")
            super().stop()

        def join(self, timeout: float | None = None) -> None:
            super().join(timeout=timeout)
            events.append("thread_joined")

    class _StubWorker:
        def __init__(self, **_kwargs: object) -> None:
            self.engine = _StreamingStubEngine()
            self.result_queue: object = None
            self.postproc_queues: object = None
            self.frontend_result_queues: object = None
            self.proxy_holds_results = False
            self.enable_postprocess_parallel = False
            self._refused_client_ids: set[int] = set()
            self._results: dict[int, object] = {}
            self._error_queue: _queue.Queue[Exception] = _queue.Queue()
            self._await_response_helper = base_worker.AwaitResponseHelper(self)
            self.await_response_thread = _ObservedManagedThread(
                self._await_response_helper,
                error_queue=self._error_queue,
                name="test_await_response_thread",
            )

        def _has_background_error(self) -> bool:
            return False

        def _pop_result(self, _cid: int) -> None:
            return None

        def set_result_queue(self, q: object) -> None:
            self.result_queue = q
            self.await_response_thread.start()

        def block_subordinates(self) -> None:
            return None

        def __enter__(self) -> "_StubWorker":
            return self

        def __exit__(self, _exc_type: object, _exc_val: object, _exc_tb: object) -> bool:
            if self.await_response_thread.is_alive():
                self.await_response_thread.stop()
                self.await_response_thread.join(timeout=5.0)
            events.append("worker_exit")
            return False

    class _StubComm:
        def barrier(self) -> None:
            return None

        def allgather(self, value: object) -> list[object]:
            return [value]

    addrs = WorkerCommIpcAddrs(
        request_queue_addr=("inproc://req-shutdown-order", key),
        worker_init_status_queue_addr=("inproc://status-shutdown-order", key),
        result_queue_addr=("inproc://res-shutdown-order", key),
    )
    orig_reset = worker_bridge.reset_worker_wire_state
    reset_calls = 0

    def _observed_reset(worker: object | None = None) -> None:
        nonlocal reset_calls
        reset_calls += 1
        if reset_calls > 1:
            events.append("reset_wire_state")
        orig_reset(worker)

    sentinel_raw = RawServeEngineFrame(pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, 0, b"", key))
    worker_errors: list[BaseException] = []

    worker_bridge.reset_worker_wire_state()
    try:
        with monkeypatch.context() as mp:
            mp.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
            mp.setattr(worker_mod, "mpi_comm", lambda: _StubComm())
            mp.setattr(worker_mod, "mpi_rank", lambda: 0)
            mp.setattr(worker_mod, "set_mpi_session_cpp", lambda _comm: None)
            mp.setattr(worker_mod, "IpcQueue", _OrderedIpcQueue)
            mp.setattr(worker_mod, "FusedIpcQueue", _OrderedIpcQueue)
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(worker_bridge, "reset_worker_wire_state", _observed_reset)

            def _run_worker() -> None:
                try:
                    worker_mod.worker_main(
                        worker_queues=addrs,
                        log_level="error",
                        worker_cls=_StubWorker,
                        ready_signal="READY",
                    )
                except BaseException as exc:
                    worker_errors.append(exc)

            wt = threading.Thread(target=_run_worker, daemon=True)
            wt.start()
            try:
                assert published_at_least_once.wait(timeout=5.0)
                req_inbox.put(sentinel_raw)
                wt.join(timeout=5.0)
            finally:
                if wt.is_alive():
                    req_inbox.put(sentinel_raw)
                    wt.join(timeout=5.0)

        assert not wt.is_alive()
        assert worker_errors == []
        assert "thread_stop" in events
        assert "thread_joined" in events
        assert "shutdown_sentinel" in events
        assert "reset_wire_state" in events

        stop_idx = events.index("thread_stop")
        joined_idx = events.index("thread_joined")
        sentinel_idx = events.index("shutdown_sentinel")
        reset_idx = events.index("reset_wire_state")
        assert stop_idx < joined_idx < sentinel_idx < reset_idx

        # No response frame may be published after the thread joined or after the sentinel.
        assert "response_frame" not in events[joined_idx:]
        assert sent_frames
        last_tag, _, _ = unpack_raw_frame(sent_frames[-1], key)
        assert last_tag == ChannelTag.SHUTDOWN_SENTINEL

        # Every response frame sent prior to shutdown has strictly monotonic frame_seq starting at 1.
        assert len(sent_frames) >= 2
        seqs: list[int] = []
        for raw in sent_frames[:-1]:
            tag, _, payload = unpack_raw_frame(raw, key)
            assert tag == ChannelTag.SERVER_MESSAGE
            smsg = pb.session_pb2.ServerMessage.FromString(payload)
            seqs.append(int(smsg.frame.frame_seq))
        assert seqs == list(range(1, len(seqs) + 1))
    finally:
        worker_bridge.reset_worker_wire_state()


def test_worker_publish_dedups_non_final_streaming_ctx_chunk_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-final streaming ctx_chunks are emitted once, suppressed on repeat, re-emitted on change, and cleared."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    cid = 991
    q = _CapQueue(key)
    worker = _fake_worker(result_queue=q)

    def _chunk_rsp(
        tok: int,
        *,
        is_final: bool = False,
        ctx_computed: int = 128,
        ctx_first_begin: int = 0,
        ctx_num_chunks: int = 2,
    ) -> ZmqStepResponse:
        return ZmqStepResponse(
            client_id=cid,
            request_id=cid,
            result=ZmqStepResult(
                is_final=is_final,
                is_request_done=is_final,
                output_token_ids=[[tok]],
                finish_reasons=[
                    ZmqFinishReason.END_ID if is_final else ZmqFinishReason.NOT_FINISHED
                ],
                ctx_computed_tokens=ctx_computed,
                ctx_first_begin=ctx_first_begin,
                ctx_num_chunks=ctx_num_chunks,
                per_pos_drafted=[0] * 16,
                per_pos_accepted=[0] * 16,
            ),
        )

    def _decode_raw_frame(raw: bytes) -> pb.output_pb2.Frame:
        tag, _, payload = unpack_raw_frame(raw, key)
        assert tag == ChannelTag.SERVER_MESSAGE
        smsg = pb.session_pb2.ServerMessage.FromString(payload)
        return smsg.frame

    worker_bridge.reset_worker_wire_state()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)

            # 1. If send_raw_proto returns 0 on chunk 1, ctx_chunks state is not committed,
            #    so retrying chunk 1 still emits PromptInfo.
            with monkeypatch.context() as mp_drop:
                mp_drop.setattr(worker_bridge, "send_raw_proto", lambda *_a, **_kw: 0)
                assert (
                    worker_bridge.worker_publish_responses(worker, [_chunk_rsp(10)], mode="strict")
                    is True
                )
            assert worker_bridge._CLIENT_CTX_CHUNKS_SENT == {}
            assert q.sent == []

            # 2. Chunk 1 emits PromptInfo with ContextChunkStats and records the sent triple.
            assert (
                worker_bridge.worker_publish_responses(worker, [_chunk_rsp(10)], mode="strict")
                is True
            )
            assert len(q.sent) == 1
            f1 = _decode_raw_frame(q.sent[0])
            assert len(f1.extras) == 1
            assert f1.extras[0].HasField("prompt_info")
            assert f1.extras[0].prompt_info.HasField("ctx_chunks")
            assert f1.extras[0].prompt_info.ctx_chunks.computed_tokens == 128
            assert f1.extras[0].prompt_info.ctx_chunks.first_begin == 0
            assert f1.extras[0].prompt_info.ctx_chunks.num_chunks == 2
            wkey = worker_bridge._worker_state_key(worker, create=False)
            assert worker_bridge._CLIENT_CTX_CHUNKS_SENT[(wkey, cid)] == (128, 0, 2)

            # 3. Chunk 2 with identical ctx_chunks suppresses PromptInfo and omits RowExtra.
            assert (
                worker_bridge.worker_publish_responses(worker, [_chunk_rsp(11)], mode="strict")
                is True
            )
            assert len(q.sent) == 2
            f2 = _decode_raw_frame(q.sent[1])
            assert len(f2.extras) == 0

            # 4. Chunk 3 with updated ctx_chunks re-emits PromptInfo and updates cached triple.
            assert (
                worker_bridge.worker_publish_responses(
                    worker,
                    [_chunk_rsp(12, ctx_computed=256, ctx_first_begin=0, ctx_num_chunks=4)],
                    mode="strict",
                )
                is True
            )
            assert len(q.sent) == 3
            f3 = _decode_raw_frame(q.sent[2])
            assert len(f3.extras) == 1
            assert f3.extras[0].HasField("prompt_info")
            assert f3.extras[0].prompt_info.ctx_chunks.computed_tokens == 256
            assert f3.extras[0].prompt_info.ctx_chunks.num_chunks == 4
            assert worker_bridge._CLIENT_CTX_CHUNKS_SENT[(wkey, cid)] == (256, 0, 4)

            # 5. Final chunk clears _CLIENT_CTX_CHUNKS_SENT for cid.
            assert (
                worker_bridge.worker_publish_responses(
                    worker,
                    [
                        _chunk_rsp(
                            13, is_final=True, ctx_computed=256, ctx_first_begin=0, ctx_num_chunks=4
                        )
                    ],
                    mode="strict",
                )
                is True
            )
            assert (wkey, cid) not in worker_bridge._CLIENT_CTX_CHUNKS_SENT

            # 6. reset_worker_wire_state() also clears _CLIENT_CTX_CHUNKS_SENT.
            assert (
                worker_bridge.worker_publish_responses(worker, [_chunk_rsp(14)], mode="strict")
                is True
            )
            assert (wkey, cid) in worker_bridge._CLIENT_CTX_CHUNKS_SENT
            worker_bridge.reset_worker_wire_state(worker)
            assert (wkey, cid) not in worker_bridge._CLIENT_CTX_CHUNKS_SENT
    finally:
        worker_bridge.reset_worker_wire_state()


def test_beam_search_prompt_logprobs_simple_format_roundtrip() -> None:
    """Beam search roundtrips prompt_logprobs_simple_format=True while keeping logprobs_simple_format=False."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import _build_native_sampling_params
    from tensorrt_llm.sampling_params import SamplingParams

    req = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(
            max_tokens=4,
            use_beam_search=True,
            best_of=2,
            logprobs=None,
            prompt_logprobs=0,
            prompt_logprobs_simple_format=True,
        ),
    ).set_id(992)
    rebuilt = _send_real_request(req, mode="strict")
    assert isinstance(rebuilt, GenerationRequest)
    assert rebuilt.sampling_params.use_beam_search is True
    assert rebuilt.sampling_params.best_of == 2
    assert rebuilt.sampling_params.logprobs is None
    assert rebuilt.sampling_params.logprobs_simple_format is False
    assert rebuilt.sampling_params.prompt_logprobs == 0
    assert rebuilt.sampling_params.prompt_logprobs_simple_format is True

    # When a beam-search wire request has both logprobs=0 and prompt_logprobs=0 with
    # logprob_rank=False, only prompt_logprobs_simple_format is enabled while
    # logprobs_simple_format stays False to satisfy SamplingParams._validate().
    proto_req = pb.request_pb2.Request(handle=993, request_id="beam-both-lp0", prompt_tokens=[1, 2])
    proto_req.sampling.beam_width = 2
    proto_req.stop.max_tokens = 4
    proto_req.output.logprobs = 0
    proto_req.output.prompt_logprobs = 0
    proto_req.output.logprob_rank = False
    cmsg = pb.session_pb2.ClientMessage(
        submit_batch=pb.session_pb2.SubmitBatch(requests=[proto_req])
    )
    sp = _build_native_sampling_params(decode_submit_batch(cmsg)[0])
    assert sp.use_beam_search is True
    assert sp.logprobs == 0
    assert sp.logprobs_simple_format is False
    assert sp.prompt_logprobs == 0
    assert sp.prompt_logprobs_simple_format is True


def test_send_shutdown_sentinel_auto_missing_hmac_bumps_pickle_fallbacks() -> None:
    """Auto-mode send_shutdown_sentinel records a pickle fallback when hmac_key is absent."""
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    class _NoHmacQueue:
        def __init__(self) -> None:
            self.hmac_key: bytes | None = None
            self.put_calls: list[tuple[object, int]] = []

        def put_noblock(self, item: object, retry: int = 1) -> None:
            self.put_calls.append((item, retry))

    q = _NoHmacQueue()
    before = worker_bridge.get_global_wire_stats()["pickle_fallbacks"]
    assert worker_bridge.send_shutdown_sentinel(q, strict=False) is True
    after = worker_bridge.get_global_wire_stats()["pickle_fallbacks"]
    assert after == before + 1
    assert q.put_calls == [(None, 4)]


def test_worker_decode_raw_frame_malformed_client_protobuf_raises_frame_format_error() -> None:
    """Malformed CLIENT_MESSAGE protobuf payload is wrapped into FrameFormatError."""
    from tensorrt_llm.executor.zmq_wire.transport import ServeEngineZmqError
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame

    key = os.urandom(32)
    # 0xFF 0xFF truncated varint is guaranteed invalid protobuf wire format.
    bad_raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, b"\xff\xff", key)
    with pytest.raises(
        FrameFormatError, match="Malformed serve_engine ClientMessage protobuf"
    ) as ei:
        worker_decode_raw_frame(bad_raw, key)
    assert isinstance(ei.value, ServeEngineZmqError)


def test_worker_publish_responses_skips_refused_lanes_in_auto_hmac_precheck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-mode HMAC pre-check ignores refused responses that will be dropped."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    q_encrypted = _CapQueue(key)

    class _PlainQueue:
        def __init__(self) -> None:
            self.hmac_key: bytes | None = None
            self.sent: list[bytes] = []

        def send_raw(self, raw: bytes) -> None:
            self.sent.append(raw)

    q_plain = _PlainQueue()

    cid_active = (0 << FRONTEND_ID_SHIFT) | 1
    cid_refused = (1 << FRONTEND_ID_SHIFT) | 2
    worker = _fake_worker(
        frontend_result_queues=[q_encrypted, q_plain],
        _refused_client_ids={cid_refused},
    )
    active_rsp = ZmqStepResponse(
        client_id=cid_active,
        request_id=cid_active,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[42]],
            finish_reasons=[ZmqFinishReason.END_ID],
        ),
    )
    refused_rsp = ZmqStepResponse(
        client_id=cid_refused,
        request_id=cid_refused,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[99]],
            finish_reasons=[ZmqFinishReason.CANCELLED],
        ),
    )

    worker_bridge.reset_worker_wire_state()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            before_fallbacks = worker_bridge.get_global_wire_stats()["pickle_fallbacks"]
            assert (
                worker_bridge.worker_publish_responses(
                    worker, [refused_rsp, active_rsp], mode="auto"
                )
                is True
            )
            after_fallbacks = worker_bridge.get_global_wire_stats()["pickle_fallbacks"]
            assert after_fallbacks == before_fallbacks
            assert len(q_encrypted.sent) == 1
            assert q_plain.sent == []
            assert cid_refused not in worker._refused_client_ids

            # Single-queue batch containing only refused responses also returns True
            # without checking result_queue HMAC or bumping pickle_fallbacks.
            cid_only_refused = 77
            single_worker = _fake_worker(
                result_queue=_PlainQueue(),
                _refused_client_ids={cid_only_refused},
            )
            only_refused_rsp = ZmqStepResponse(
                client_id=cid_only_refused,
                request_id=cid_only_refused,
                result=ZmqStepResult(
                    is_final=True,
                    is_request_done=True,
                    output_token_ids=[[5]],
                    finish_reasons=[ZmqFinishReason.CANCELLED],
                ),
            )
            assert (
                worker_bridge.worker_publish_responses(
                    single_worker, [only_refused_rsp], mode="auto"
                )
                is True
            )
            assert worker_bridge.get_global_wire_stats()["pickle_fallbacks"] == after_fallbacks
            assert cid_only_refused not in single_worker._refused_client_ids
    finally:
        worker_bridge.reset_worker_wire_state()


def test_worker_publish_responses_clears_wire_caches_on_send_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When send_raw_proto raises on a lane with terminal/error responses, wire caches are cleared."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    q0 = _CapQueue(key)

    class _FailingQueue(_CapQueue):
        def send_raw(self, raw: bytes) -> None:
            raise RuntimeError("transport send boom")

    q1 = _FailingQueue(key)
    q2 = _CapQueue(key)
    worker = _fake_worker(frontend_result_queues=[q0, q1, q2])

    cid_l0 = (0 << FRONTEND_ID_SHIFT) | 10
    cid_l1_err = (1 << FRONTEND_ID_SHIFT) | 20
    cid_l2_fin = (2 << FRONTEND_ID_SHIFT) | 30

    rsp_l0 = ZmqStepResponse(
        client_id=cid_l0,
        request_id=cid_l0,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[1]],
            finish_reasons=[ZmqFinishReason.END_ID],
        ),
    )
    rsp_l1_err = ErrorResponse(cid_l1_err, "boom", cid_l1_err)
    rsp_l2_fin = ZmqStepResponse(
        client_id=cid_l2_fin,
        request_id=cid_l2_fin,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[2]],
            finish_reasons=[ZmqFinishReason.END_ID],
        ),
    )

    worker_bridge.reset_worker_wire_state()
    try:
        wkey = worker_bridge._worker_state_key(worker)
        for cid in (cid_l0, cid_l1_err, cid_l2_fin):
            worker_bridge._CLIENT_FIRST_GEN_TOKEN[(wkey, cid)] = 7
            worker_bridge._CLIENT_PROMPT_LP_SENT.add((wkey, cid, 0))
            worker_bridge._CLIENT_CTX_CHUNKS_SENT[(wkey, cid)] = (128, 0, 2)

        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            with pytest.raises(RuntimeError, match="transport send boom"):
                worker_bridge.worker_publish_responses(
                    worker, [rsp_l0, rsp_l1_err, rsp_l2_fin], mode="strict"
                )

        # Lane 0 succeeded and was cleaned up + popped.
        # Lanes 1 (failed) and 2 (unsent) clear wire caches, while keeping worker._results
        # intact because their terminal frames were never sent.
        assert cid_l0 in worker.popped
        assert cid_l1_err not in worker.popped
        assert cid_l2_fin not in worker.popped
        for cid in (cid_l0, cid_l1_err, cid_l2_fin):
            assert (wkey, cid) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN
            assert (wkey, cid, 0) not in worker_bridge._CLIENT_PROMPT_LP_SENT
            assert (wkey, cid) not in worker_bridge._CLIENT_CTX_CHUNKS_SENT
    finally:
        worker_bridge.reset_worker_wire_state()


def test_finish_reason_cache_concurrent_init_publishes_map_and_tuple_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent readers initializing finish-reason caches never see map set before tuple."""
    import threading

    from tensorrt_llm.executor.zmq_wire import codec

    monkeypatch.setattr(codec, "_FINISH_REASON_CACHE", None)
    monkeypatch.setattr(codec, "_FINISH_REASON_TUPLE_CACHE", None)

    barrier = threading.Barrier(8)
    errors: list[BaseException] = []
    results: list[tuple[object, object]] = []
    results_lock = threading.Lock()

    def _worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            if idx % 2 == 0:
                m = codec._get_finish_reason_map()
                t = codec._get_finish_reason_tuple()
            else:
                t = codec._get_finish_reason_tuple()
                m = codec._get_finish_reason_map()
            with results_lock:
                results.append((m, t))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=5.0)
        assert not th.is_alive()

    assert errors == []
    assert len(results) == 8
    first_map, first_tuple = results[0]
    for m, t in results[1:]:
        assert m is first_map
        assert t is first_tuple


def test_auto_mode_pickle_final_clears_worker_wire_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retiring a request via BaseWorker._pop_result after pickle fallback clears wire caches."""
    import threading

    from tensorrt_llm.executor.base_worker import BaseWorker
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    worker = BaseWorker.__new__(BaseWorker)
    worker._collective_shutdown_failed = True
    worker._results_lock = threading.Lock()
    worker._results = {4101: object()}
    worker._client_id_to_request_id = {4101: 4101}

    worker_bridge.reset_worker_wire_state()
    try:
        wkey = worker_bridge._worker_state_key(worker)
        worker_bridge._CLIENT_FIRST_GEN_TOKEN[(wkey, 4101)] = 99
        worker_bridge._CLIENT_PROMPT_LP_SENT.add((wkey, 4101, 0))
        worker_bridge._CLIENT_CTX_CHUNKS_SENT[(wkey, 4101)] = (64, 0, 1)

        popped = worker._pop_result(4101)
        assert popped is not None
        assert (wkey, 4101) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN
        assert (wkey, 4101, 0) not in worker_bridge._CLIENT_PROMPT_LP_SENT
        assert (wkey, 4101) not in worker_bridge._CLIENT_CTX_CHUNKS_SENT
    finally:
        worker_bridge.reset_worker_wire_state()


def test_proxy_decode_timing_milestones_cancelled_and_early_seq_final() -> None:
    """Cancelled empty finals keep unreached milestones at 0 while early-finishing n>1 sequences reach last_token."""
    import datetime

    from tensorrt_llm.bindings.executor import RequestPerfMetrics
    from tensorrt_llm.executor.utils import ResponseWrapper
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.metrics.enums import RequestEventTiming
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    base_s = 400.0
    base_ns = int(base_s * 1e9)
    base_td = datetime.timedelta(seconds=base_s)

    # 1. Cancelled final response before scheduling (optional milestones omitted, no output tokens):
    #    FIRST_SCHEDULED_TIME, FIRST_TOKEN_TIME, and LAST_TOKEN_TIME remain 0 / timedelta(0).
    cid_cancel_unsched = 1101
    cancel_unsched_rsp = ZmqStepResponse(
        client_id=cid_cancel_unsched,
        request_id=cid_cancel_unsched,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[]],
            finish_reasons=[ZmqFinishReason.CANCELLED],
            request_perf_metrics={
                "host_accept_ns": base_ns,
                "first_iter": 0,
                "last_iter": 0,
            },
        ),
    )
    results_map_1 = {
        cid_cancel_unsched: types.SimpleNamespace(
            sampling_params=SamplingParams(max_tokens=8, return_perf_metrics=True)
        )
    }
    smsg_1 = encode_step_responses([cancel_unsched_rsp], frame_seq=1)
    raw_1 = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg_1.SerializeToString(), key)
    (out_1,) = proxy_decode_raw_frame(raw_1, key, results_map=results_map_1)
    assert isinstance(out_1, ResponseWrapper)
    ev_1 = out_1.request_perf_metrics
    assert ev_1 is not None
    assert ev_1[RequestEventTiming.ARRIVAL_TIME] == pytest.approx(base_s)
    assert ev_1[RequestEventTiming.FIRST_SCHEDULED_TIME] == 0.0
    assert ev_1[RequestEventTiming.FIRST_TOKEN_TIME] == 0.0
    assert ev_1[RequestEventTiming.LAST_TOKEN_TIME] == 0.0
    rpm_1 = require_step_result(out_1).request_perf_metrics
    assert isinstance(rpm_1, RequestPerfMetrics)
    assert rpm_1.timing_metrics.arrival_time == base_td
    assert rpm_1.timing_metrics.first_scheduled_time == datetime.timedelta(0)
    assert rpm_1.timing_metrics.first_token_time == datetime.timedelta(0)
    assert rpm_1.timing_metrics.last_token_time == datetime.timedelta(0)
    assert rpm_1.last_iter == 0

    # 2. Cancelled final response after scheduling (first_scheduled_us=500, token milestones omitted):
    #    FIRST_SCHEDULED_TIME is restored while FIRST_TOKEN_TIME and LAST_TOKEN_TIME stay 0.
    cid_cancel_sched = 1102
    cancel_sched_rsp = ZmqStepResponse(
        client_id=cid_cancel_sched,
        request_id=cid_cancel_sched,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[]],
            finish_reasons=[ZmqFinishReason.CANCELLED],
            request_perf_metrics={
                "host_accept_ns": base_ns,
                "first_scheduled_us": 500,
                "first_iter": 0,
                "last_iter": 0,
            },
        ),
    )
    results_map_2 = {
        cid_cancel_sched: types.SimpleNamespace(
            sampling_params=SamplingParams(max_tokens=8, return_perf_metrics=True)
        )
    }
    smsg_2 = encode_step_responses([cancel_sched_rsp], frame_seq=2)
    raw_2 = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg_2.SerializeToString(), key)
    (out_2,) = proxy_decode_raw_frame(raw_2, key, results_map=results_map_2)
    assert isinstance(out_2, ResponseWrapper)
    ev_2 = out_2.request_perf_metrics
    assert ev_2 is not None
    expected_sched_s = base_s + 500e-6
    assert ev_2[RequestEventTiming.ARRIVAL_TIME] == pytest.approx(base_s)
    assert ev_2[RequestEventTiming.FIRST_SCHEDULED_TIME] == pytest.approx(expected_sched_s)
    assert ev_2[RequestEventTiming.FIRST_TOKEN_TIME] == 0.0
    assert ev_2[RequestEventTiming.LAST_TOKEN_TIME] == 0.0
    rpm_2 = require_step_result(out_2).request_perf_metrics
    assert isinstance(rpm_2, RequestPerfMetrics)
    assert rpm_2.timing_metrics.arrival_time == base_td
    assert rpm_2.timing_metrics.first_scheduled_time == datetime.timedelta(seconds=expected_sched_s)
    assert rpm_2.timing_metrics.first_token_time == datetime.timedelta(0)
    assert rpm_2.timing_metrics.last_token_time == datetime.timedelta(0)

    # 3. Early-finishing sequence in an n > 1 request (ROW_FLAG_SEQ_FINAL set, is_request_done=False,
    #    1 token, END_ID, zero delta at iter 0): res.is_final stays False while LAST_TOKEN_TIME
    #    is marked reached at arrival_time.
    cid_early_seq = 1103
    early_seq_rsp = ZmqStepResponse(
        client_id=cid_early_seq,
        request_id=cid_early_seq,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            sequence_index=0,
            row_flags=wc.ROW_FLAG_SEQ_FINAL,
            output_token_ids=[[42]],
            finish_reasons=[ZmqFinishReason.END_ID],
            request_perf_metrics={
                "host_accept_ns": base_ns,
                "first_scheduled_us": 0,
                "first_token_us": 0,
                "last_token_us": 0,
                "first_iter": 0,
                "last_iter": 0,
            },
        ),
    )
    results_map_3 = {
        cid_early_seq: types.SimpleNamespace(
            sampling_params=SamplingParams(
                max_tokens=8, n=2, temperature=0.8, return_perf_metrics=True
            )
        )
    }
    smsg_3 = encode_step_responses([early_seq_rsp], frame_seq=3)
    raw_3 = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg_3.SerializeToString(), key)
    (out_3,) = proxy_decode_raw_frame(raw_3, key, results_map=results_map_3)
    assert isinstance(out_3, ResponseWrapper)
    result = require_step_result(out_3)
    assert result.is_final is False
    assert result.is_request_done is False
    assert (result.row_flags & wc.ROW_FLAG_SEQ_FINAL) != 0
    ev_3 = out_3.request_perf_metrics
    assert ev_3 is not None
    assert ev_3[RequestEventTiming.ARRIVAL_TIME] == pytest.approx(base_s)
    assert ev_3[RequestEventTiming.FIRST_SCHEDULED_TIME] == pytest.approx(base_s)
    assert ev_3[RequestEventTiming.FIRST_TOKEN_TIME] == pytest.approx(base_s)
    assert ev_3[RequestEventTiming.LAST_TOKEN_TIME] == pytest.approx(base_s)
    rpm_3 = result.request_perf_metrics
    assert isinstance(rpm_3, RequestPerfMetrics)
    assert rpm_3.timing_metrics.arrival_time == base_td
    assert rpm_3.timing_metrics.first_scheduled_time == base_td
    assert rpm_3.timing_metrics.first_token_time == base_td
    assert rpm_3.timing_metrics.last_token_time == base_td


def test_worker_publish_serialized_ctx_chunks_dedup_guards_multi_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serialized LlmResult suppresses ctx_chunks without deserializing for n=1, but never for n>1."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    cid_multi = 1201
    cid_single = 1202
    q = _CapQueue(key)
    worker = _fake_worker(
        result_queue=q,
        _results={
            cid_multi: types.SimpleNamespace(
                _streaming=True,
                sampling_params=SamplingParams(max_tokens=8, n=2, temperature=0.8),
            ),
            cid_single: types.SimpleNamespace(
                _streaming=True,
                sampling_params=SamplingParams(max_tokens=8, n=1),
            ),
        },
    )

    class _FakeSerializedLlmResult:
        def __init__(
            self,
            *,
            tok: int,
            seq_idx: int,
            is_seq_final: bool,
            finish_reason: ZmqFinishReason,
        ) -> None:
            self._result: bytes | object = b"serialized-cpp-bytes"
            self.is_final = False
            self.ctx_computed_tokens = 128
            self.ctx_first_begin = 0
            self.ctx_num_chunks = 2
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
            self._payload = types.SimpleNamespace(
                output_token_ids=[[tok]],
                finish_reasons=[finish_reason],
                sequence_index=seq_idx,
                is_sequence_final=is_seq_final,
                decoding_iter=1,
                avg_decoded_tokens_per_iter=1.0,
                context_phase_params=None,
                request_perf_metrics=None,
            )

        def deserialize(self) -> None:
            self._result = self._payload

        def __getattr__(self, item: str) -> object:
            return getattr(self._result, item)

    @dataclasses.dataclass
    class _FakeSerializedRsp:
        client_id: int
        request_id: int
        result: _FakeSerializedLlmResult
        error_msg: Optional[str] = None

        def has_error(self) -> bool:
            return self.error_msg is not None

    def _decode_raw_frame(raw: bytes) -> pb.output_pb2.Frame:
        tag, _, payload = unpack_raw_frame(raw, key)
        assert tag == ChannelTag.SERVER_MESSAGE
        smsg = pb.session_pb2.ServerMessage.FromString(payload)
        return smsg.frame

    worker_bridge.reset_worker_wire_state()
    try:
        recorded_calls: list[tuple[Optional[set[int]], list[bool]]] = []
        orig_encode = worker_bridge.encode_step_responses_bytes

        def _spy_encode(rsps: Sequence[object], **kwargs: object) -> bytes:
            sup = kwargs.get("suppress_ctx_chunks_cids")
            sup_copy = set(sup) if sup is not None else None
            still_bytes = [
                isinstance(getattr(getattr(r, "result", None), "_result", None), bytes)
                for r in rsps
            ]
            recorded_calls.append((sup_copy, still_bytes))
            return orig_encode(rsps, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(worker_bridge, "encode_step_responses_bytes", _spy_encode)

            # 1. Multi-sequence (n=2) serialized LlmResult: chunk 1 (non-final) and chunk 2
            #    (early-finishing sequence with is_final=False in __dict__ and
            #    is_sequence_final=True in _result) must NEVER populate _CLIENT_CTX_CHUNKS_SENT
            #    or pass cid_multi in suppress_ctx_chunks_cids, and chunk 2 preserves ctx_chunks.
            multi_c1 = _FakeSerializedRsp(
                client_id=cid_multi,
                request_id=cid_multi,
                result=_FakeSerializedLlmResult(
                    tok=10,
                    seq_idx=0,
                    is_seq_final=False,
                    finish_reason=ZmqFinishReason.NOT_FINISHED,
                ),
            )
            multi_c2_seq_final = _FakeSerializedRsp(
                client_id=cid_multi,
                request_id=cid_multi,
                result=_FakeSerializedLlmResult(
                    tok=11,
                    seq_idx=0,
                    is_seq_final=True,
                    finish_reason=ZmqFinishReason.END_ID,
                ),
            )
            assert worker_bridge.worker_publish_responses(worker, [multi_c1], mode="strict") is True
            wkey = worker_bridge._worker_state_key(worker, create=False)
            assert (wkey, cid_multi) not in worker_bridge._CLIENT_CTX_CHUNKS_SENT
            assert recorded_calls[-1] == (None, [True])

            assert (
                worker_bridge.worker_publish_responses(worker, [multi_c2_seq_final], mode="strict")
                is True
            )
            assert (wkey, cid_multi) not in worker_bridge._CLIENT_CTX_CHUNKS_SENT
            assert recorded_calls[-1] == (None, [True])
            f_multi_final = _decode_raw_frame(q.sent[-1])
            assert len(f_multi_final.extras) == 1
            assert f_multi_final.extras[0].HasField("final_info")
            assert f_multi_final.extras[0].final_info.HasField("ctx_chunks")
            assert f_multi_final.extras[0].final_info.ctx_chunks.computed_tokens == 128
            assert f_multi_final.extras[0].final_info.ctx_chunks.num_chunks == 2

            # 2. Single-sequence (n=1) serialized LlmResult: chunk 1 records ctx_chunks without
            #    deserializing, and chunk 2 passes cid_single in suppress_ctx_chunks_cids without
            #    deserializing prior to encoding, suppressing redundant PromptInfo.
            single_c1 = _FakeSerializedRsp(
                client_id=cid_single,
                request_id=cid_single,
                result=_FakeSerializedLlmResult(
                    tok=20,
                    seq_idx=0,
                    is_seq_final=False,
                    finish_reason=ZmqFinishReason.NOT_FINISHED,
                ),
            )
            single_c2 = _FakeSerializedRsp(
                client_id=cid_single,
                request_id=cid_single,
                result=_FakeSerializedLlmResult(
                    tok=21,
                    seq_idx=0,
                    is_seq_final=False,
                    finish_reason=ZmqFinishReason.NOT_FINISHED,
                ),
            )
            assert (
                worker_bridge.worker_publish_responses(worker, [single_c1], mode="strict") is True
            )
            assert worker_bridge._CLIENT_CTX_CHUNKS_SENT[(wkey, cid_single)] == (128, 0, 2)
            assert recorded_calls[-1] == (None, [True])
            f_single_1 = _decode_raw_frame(q.sent[-1])
            assert len(f_single_1.extras) == 1
            assert f_single_1.extras[0].HasField("prompt_info")
            assert f_single_1.extras[0].prompt_info.HasField("ctx_chunks")

            assert (
                worker_bridge.worker_publish_responses(worker, [single_c2], mode="strict") is True
            )
            assert recorded_calls[-1] == ({cid_single}, [True])
            f_single_2 = _decode_raw_frame(q.sent[-1])
            assert len(f_single_2.extras) == 0
    finally:
        worker_bridge.reset_worker_wire_state()


def test_strict_background_error_precedes_unsupported_check_and_refuse_avoids_serialized_getattr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict publish checks background error before unsupported reason and reads serialized __dict__."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    q = _CapQueue(key)

    bg_errors_consumed: list[int] = []
    aborted_ids: list[int] = []
    unsupported_called: list[int] = []

    def _create_bg_err(rsp: object) -> ErrorResponse:
        cid = int(getattr(rsp, "client_id", 0))
        bg_errors_consumed.append(cid)
        return ErrorResponse(cid, "worker background crash", int(getattr(rsp, "request_id", cid)))

    worker = _fake_worker(
        result_queue=q,
        _has_background_error=lambda: len(bg_errors_consumed) == 0,
        _create_error_response=_create_bg_err,
        abort_request=aborted_ids.append,
    )

    rsp_bg = ZmqStepResponse(
        client_id=1301,
        request_id=1301,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[1]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
        ),
    )

    def _spy_unsupported(w: object, r: object) -> Optional[str]:
        unsupported_called.append(int(getattr(r, "client_id", 0)))
        return "synthetic unsupported reason"

    worker_bridge.reset_worker_wire_state()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(worker_bridge, "_unsupported_response_reason", _spy_unsupported)

            assert worker_bridge.worker_publish_responses(worker, [rsp_bg], mode="strict") is True
            assert bg_errors_consumed == [1301]
            assert unsupported_called == []
            assert aborted_ids == []

        # _refuse_unsupported_response must read serialized LlmResult.__dict__ without calling
        # __getattr__ on _result bytes (for both non-final and final serialized results).
        getattr_calls: list[str] = []

        class _StrictSerializedLlmResult:
            def __init__(self, *, is_final: bool) -> None:
                self._result: bytes = b"serialized-cpp-bytes"
                self.is_final = is_final

            def __getattr__(self, item: str) -> object:
                getattr_calls.append(item)
                return getattr(self._result, item)

        @dataclasses.dataclass
        class _SerializedRsp:
            client_id: int
            request_id: int
            result: _StrictSerializedLlmResult

            def has_error(self) -> bool:
                return False

        refused_aborts: list[int] = []
        refuse_worker = _fake_worker(
            result_queue=q,
            abort_request=refused_aborts.append,
        )

        non_final_rsp = _SerializedRsp(
            client_id=1302,
            request_id=1302,
            result=_StrictSerializedLlmResult(is_final=False),
        )
        err_non_final = worker_bridge._refuse_unsupported_response(
            refuse_worker, non_final_rsp, "unsupported tensor"
        )
        assert isinstance(err_non_final, ErrorResponse)
        assert getattr_calls == []
        assert refused_aborts == [1302]
        assert 1302 in refuse_worker._refused_client_ids

        final_rsp = _SerializedRsp(
            client_id=1303,
            request_id=1303,
            result=_StrictSerializedLlmResult(is_final=True),
        )
        err_final = worker_bridge._refuse_unsupported_response(
            refuse_worker, final_rsp, "unsupported tensor"
        )
        assert isinstance(err_final, ErrorResponse)
        assert getattr_calls == []
        assert refused_aborts == [1302]
        assert 1303 not in refuse_worker._refused_client_ids
    finally:
        worker_bridge.reset_worker_wire_state()


def test_build_native_sampling_params_preserves_greedy_multi_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker reconstructs frontend-accepted greedy n/best_of > 1 without TLLM_ALLOW_N_GREEDY_DECODING."""
    from tensorrt_llm.executor.zmq_wire.codec import DecodedRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import _build_native_sampling_params

    monkeypatch.delenv("TLLM_ALLOW_N_GREEDY_DECODING", raising=False)

    def _make_dreq(handle: int, request_id: str, sampling: dict[str, object]) -> DecodedRequest:
        return DecodedRequest(
            handle=handle,
            request_id=request_id,
            prompt_tokens=[1, 2, 3],
            encoder_input_tokens=[],
            streaming=False,
            queue_age_us=None,
            sampling=sampling,
            stop={"max_tokens": 8},
            output={},
            guided=None,
            lora=None,
            logits_processors=[],
            sched=None,
            trace=None,
            kv=None,
            mm=None,
        )

    dreq_greedy_multi = _make_dreq(1401, "greedy-multi", {"num_sequences": 2})
    sp = _build_native_sampling_params(dreq_greedy_multi)
    assert sp.n == 2
    assert sp.best_of == 2
    assert sp.temperature is None
    assert "TLLM_ALLOW_N_GREEDY_DECODING" not in os.environ

    # Invalid fields alongside greedy multi-return must still be rejected by SamplingParams validation.
    dreq_invalid_temp = _make_dreq(
        1402, "greedy-multi-bad-temp", {"num_sequences": 2, "temperature": -1.0}
    )
    with pytest.raises(ValueError, match="temperature"):
        _build_native_sampling_params(dreq_invalid_temp)

    # Explicit temperature=0.0 with another invalid field (e.g. top_p=2.0) also fails validation.
    dreq_invalid_top_p = _make_dreq(
        1403,
        "greedy-multi-bad-top-p",
        {"num_sequences": 2, "temperature": 0.0, "top_p": 2.0},
    )
    with pytest.raises(ValueError, match="top_p"):
        _build_native_sampling_params(dreq_invalid_top_p)


def test_streaming_multi_seq_prompt_logprobs_no_mutate_and_seq1_before_seq0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-seq streaming prompt_logprobs uses get_result() without mutating _result and resolves seq1 first."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.result import LogProbsResult, ResponseWrapper
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    q = _CapQueue(key)
    cid = 1501

    gen_res = types.SimpleNamespace(
        _streaming=True,
        sampling_params=SamplingParams(max_tokens=8, n=2, temperature=0.8),
        _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 99]),
    )
    worker = _fake_worker(result_queue=q, _results={cid: gen_res})

    # Prompt tokens [1, 99]; seq 1's first generated token is 200 (not in top-1 token 10),
    # seq 0's first generated token is 100.
    plp_seq1 = [
        {10: Logprob(-0.1, 1), 99: Logprob(-2.0, 5)},
        {10: Logprob(-0.2, 1), 200: Logprob(-1.8, 6)},
    ]
    plp_seq0 = [
        {10: Logprob(-0.1, 1), 99: Logprob(-2.0, 5)},
        {10: Logprob(-0.2, 1), 100: Logprob(-1.5, 4)},
    ]

    class _SerializedMultiSeqResult:
        def __init__(self, *, seq_idx: int, tok: int) -> None:
            self._result: bytes | object = b"serialized-cpp-bytes"
            self.is_final = False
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
            self.get_result_calls = 0
            self.deserialize_calls = 0
            self._payload = types.SimpleNamespace(
                output_token_ids=[[tok]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                sequence_index=seq_idx,
                is_sequence_final=False,
                decoding_iter=1,
                avg_decoded_tokens_per_iter=1.0,
                context_phase_params=None,
                request_perf_metrics=None,
            )

        def get_result(self) -> object:
            self.get_result_calls += 1
            return self._payload

        def deserialize(self) -> None:
            self.deserialize_calls += 1
            self._result = self._payload

        def __getattr__(self, item: str) -> object:
            return getattr(self._result, item)

    @dataclasses.dataclass
    class _SerializedRsp:
        client_id: int
        request_id: int
        result: _SerializedMultiSeqResult
        error_msg: Optional[str] = None

        def has_error(self) -> bool:
            return self.error_msg is not None

    seen_before_encode: list[tuple[bool, Optional[dict[int | tuple[int, int], int]]]] = []
    orig_encode = worker_bridge.encode_step_responses_bytes

    def _spy_encode(rsps: Sequence[object], **kwargs: object) -> bytes:
        inner = getattr(rsps[0], "_response", rsps[0])
        res_obj = getattr(inner, "result", None)
        still_bytes = isinstance(getattr(res_obj, "_result", None), bytes)
        fg = kwargs.get("first_gen_token_by_client")
        seen_before_encode.append((still_bytes, dict(fg) if isinstance(fg, dict) else None))
        return orig_encode(rsps, **kwargs)

    worker_bridge.reset_worker_wire_state()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(worker_bridge, "encode_step_responses_bytes", _spy_encode)

            # 1. seq_idx=1 chunk 1 arrives before seq_idx=0 with no cached first token on gen_res.
            res_s1_c1 = _SerializedMultiSeqResult(seq_idx=1, tok=200)
            rsp_s1_c1 = ResponseWrapper(
                _SerializedRsp(client_id=cid, request_id=cid, result=res_s1_c1),
                LogProbsResult(prompt=plp_seq1),
                None,
            )
            assert (
                worker_bridge.worker_publish_responses(worker, [rsp_s1_c1], mode="strict") is True
            )
            wkey = worker_bridge._worker_state_key(worker, create=False)
            assert res_s1_c1.get_result_calls == 1
            # worker_bridge left _result as bytes before entering encode_step_responses_bytes
            # (the encoder itself may deserialize chunk 1 to serialize prompt_logprobs).
            assert seen_before_encode[-1] == (True, {(cid, 1): 200})
            assert (wkey, cid) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN
            _, _, payload_s1 = unpack_raw_frame(q.sent[-1], key)
            dec_s1 = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload_s1))[0]
            assert dec_s1.result is not None and dec_s1.result.prompt_logprobs is not None
            assert 200 in dec_s1.result.prompt_logprobs["entries"][1]
            assert dec_s1.result.prompt_logprobs["entries"][1][200].rank == 6

            # 2. seq_idx=0 chunk 1 seeds _CLIENT_FIRST_GEN_TOKEN without calling deserialize() before encode.
            res_s0_c1 = _SerializedMultiSeqResult(seq_idx=0, tok=100)
            rsp_s0_c1 = ResponseWrapper(
                _SerializedRsp(client_id=cid, request_id=cid, result=res_s0_c1),
                LogProbsResult(prompt=plp_seq0),
                None,
            )
            assert (
                worker_bridge.worker_publish_responses(worker, [rsp_s0_c1], mode="strict") is True
            )
            assert res_s0_c1.get_result_calls == 1
            assert seen_before_encode[-1] == (True, {cid: 100})
            assert worker_bridge._CLIENT_FIRST_GEN_TOKEN[(wkey, cid)] == 100

            # 3. seq_idx=1 chunk 2 strips redundant prompt wrapper and leaves _result as bytes
            #    throughout worker_bridge (ready for zero-deserialize C++ encodeStepFast).
            res_s1_c2 = _SerializedMultiSeqResult(seq_idx=1, tok=201)
            rsp_s1_c2 = ResponseWrapper(
                _SerializedRsp(client_id=cid, request_id=cid, result=res_s1_c2),
                LogProbsResult(prompt=plp_seq1),
                None,
            )
            assert (
                worker_bridge.worker_publish_responses(worker, [rsp_s1_c2], mode="strict") is True
            )
            assert res_s1_c2.get_result_calls == 1
            assert seen_before_encode[-1] == (True, None)
            _, _, payload_s1_c2 = unpack_raw_frame(q.sent[-1], key)
            dec_s1_c2 = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload_s1_c2))[0]
            assert dec_s1_c2.result is not None and dec_s1_c2.result.prompt_logprobs is None
    finally:
        worker_bridge.reset_worker_wire_state()


def test_worker_iter_counter_rolls_back_when_no_lane_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_WORKER_ITER_COUNTER rolls back if lane 0 send raises or every lane returns sent == 0."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)

    class _FailingQueue:
        hmac_key = key

        def send_raw(self, _data: bytes) -> None:
            raise RuntimeError("lane 0 boom")

    def _make_rsp(cid: int) -> ZmqStepResponse:
        return ZmqStepResponse(
            client_id=cid,
            request_id=cid,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                output_token_ids=[[7]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            ),
        )

    worker_bridge.reset_worker_wire_state()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)

            # 1. Lane 0 send raises before any lane is sent -> iter counter rolls back.
            w_fail = _fake_worker(
                frontend_result_queues=[_FailingQueue(), _CapQueue(key)],
            )
            cid_l0 = (0 << FRONTEND_ID_SHIFT) | 1
            cid_l1 = (1 << FRONTEND_ID_SHIFT) | 2
            with pytest.raises(RuntimeError, match="lane 0 boom"):
                worker_bridge.worker_publish_responses(
                    w_fail, [_make_rsp(cid_l0), _make_rsp(cid_l1)], mode="strict"
                )
            assert worker_bridge._WORKER_ITER_COUNTER == 0
            assert worker_bridge._WORKER_FRAME_SEQ == {}

            # 2. All lanes return sent == 0 -> iter counter rolls back.
            w_zero = _fake_worker(
                frontend_result_queues=[_CapQueue(key), _CapQueue(key)],
            )
            mp.setattr(worker_bridge, "send_raw_proto", lambda *_a, **_kw: 0)
            assert (
                worker_bridge.worker_publish_responses(
                    w_zero, [_make_rsp(cid_l0), _make_rsp(cid_l1)], mode="strict"
                )
                is True
            )
            assert worker_bridge._WORKER_ITER_COUNTER == 0
            assert worker_bridge._WORKER_FRAME_SEQ == {}

            # 3. Lane 0 succeeds while lane 1 returns sent == 0 -> iter counter is kept.
            send_results = iter([64, 0])
            mp.setattr(worker_bridge, "send_raw_proto", lambda *_a, **_kw: next(send_results))
            assert (
                worker_bridge.worker_publish_responses(
                    w_zero, [_make_rsp(cid_l0), _make_rsp(cid_l1)], mode="strict"
                )
                is True
            )
            assert worker_bridge._WORKER_ITER_COUNTER == 1
    finally:
        worker_bridge.reset_worker_wire_state()


def test_worker_publish_multi_frontend_handles_client_id_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-frontend worker_publish_responses normalizes client_id=None to lane 0 without TypeError."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    q0 = _CapQueue(key)
    q1 = _CapQueue(key)
    worker = _fake_worker(frontend_result_queues=[q0, q1])
    rsp_none = ErrorResponse(None, "none client id error", None)

    worker_bridge.reset_worker_wire_state()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            assert worker_bridge.worker_publish_responses(worker, [rsp_none], mode="auto") is True
            assert len(q0.sent) == 1
            assert len(q1.sent) == 0
            assert worker.popped == [0]

            _, _, payload = unpack_raw_frame(q0.sent[0], key)
            decoded = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload))
            assert len(decoded) == 1
            assert decoded[0].client_id == 0
            assert decoded[0].has_error()
    finally:
        worker_bridge.reset_worker_wire_state()


def test_build_native_sampling_params_preserves_mixed_stop_and_bad_sequence_order() -> None:
    """Mixed single/multi-token stop and bad sequences preserve exact order; single-only keeps token_ids."""
    from tensorrt_llm.executor.zmq_wire.codec import DecodedRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import _build_native_sampling_params

    def _dreq(stop: dict[str, object]) -> DecodedRequest:
        return DecodedRequest(
            handle=1,
            request_id="1",
            prompt_tokens=[1, 2],
            encoder_input_tokens=[],
            streaming=False,
            queue_age_us=None,
            sampling={},
            stop=stop,
            output={},
            guided=None,
            lora=None,
            logits_processors=[],
            sched=None,
            trace=None,
            kv=None,
            mm=None,
        )

    sp_mixed = _build_native_sampling_params(
        _dreq({"sequences": [[10, 11], [42]], "bad_sequences": [[7, 8], [9]]})
    )
    assert sp_mixed._get_stop_words() == [[10, 11], [42]]
    assert sp_mixed._get_bad_words() == [[7, 8], [9]]
    assert sp_mixed.stop_token_ids is None
    assert sp_mixed.bad_token_ids is None

    sp_single = _build_native_sampling_params(
        _dreq({"sequences": [[42], [43]], "bad_sequences": [[9], [10]]})
    )
    assert sp_single.stop_token_ids == [42, 43]
    assert sp_single._get_stop_words() == [[42], [43]]
    assert sp_single.bad_token_ids == [9, 10]
    assert sp_single._get_bad_words() == [[9], [10]]


def test_worker_publish_abandoned_lane_pops_done_cids_and_clears_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Send error keeps unsent worker._results intact while sent == 0 cleans up dropped lanes."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)

    def _done_rsp(lane: int, local_id: int) -> ZmqStepResponse:
        cid = (lane << FRONTEND_ID_SHIFT) | local_id
        return ZmqStepResponse(
            client_id=cid,
            request_id=cid,
            result=ZmqStepResult(
                is_final=True,
                is_request_done=True,
                output_token_ids=[[11]],
                finish_reasons=[ZmqFinishReason.END_ID],
            ),
        )

    # Case 1: Lane 1 raises in send_raw_proto.
    cid0 = (0 << FRONTEND_ID_SHIFT) | 101
    cid1 = (1 << FRONTEND_ID_SHIFT) | 102
    worker_err = _fake_worker(
        frontend_result_queues=[_CapQueue(key), _CapQueue(key)],
        _results={cid0: object(), cid1: object()},
    )
    orig_pop_err = worker_err._pop_result

    def _pop_err(cid: int) -> None:
        worker_err._results.pop(cid, None)
        orig_pop_err(cid)

    worker_err._pop_result = _pop_err

    worker_bridge.reset_worker_wire_state()
    try:
        wkey_err = worker_bridge._worker_state_key(worker_err)
        for cid in (cid0, cid1):
            worker_bridge._CLIENT_FIRST_GEN_TOKEN[(wkey_err, cid)] = 5
            worker_bridge._CLIENT_PROMPT_LP_SENT.add((wkey_err, cid, 0))
            worker_bridge._CLIENT_CTX_CHUNKS_SENT[(wkey_err, cid)] = (64, 0, 1)

        def _send_fail_lane1(
            queue_obj: object,
            channel_tag: object,
            sub_tag: int,
            msg: object,
            **kwargs: object,
        ) -> int:
            del queue_obj, channel_tag, msg, kwargs
            if sub_tag == 1:
                raise RuntimeError("lane 1 send error")
            return 64

        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(worker_bridge, "send_raw_proto", _send_fail_lane1)
            with pytest.raises(RuntimeError, match="lane 1 send error"):
                worker_bridge.worker_publish_responses(
                    worker_err, [_done_rsp(0, 101), _done_rsp(1, 102)], mode="strict"
                )

        assert cid0 in worker_err.popped and cid1 not in worker_err.popped
        assert cid0 not in worker_err._results and cid1 in worker_err._results
        for cid in (cid0, cid1):
            assert (wkey_err, cid) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN
            assert (wkey_err, cid, 0) not in worker_bridge._CLIENT_PROMPT_LP_SENT
            assert (wkey_err, cid) not in worker_bridge._CLIENT_CTX_CHUNKS_SENT

        # Case 2: Lane 0 succeeds while lane 1 returns sent == 0.
        cid2 = (0 << FRONTEND_ID_SHIFT) | 201
        cid3 = (1 << FRONTEND_ID_SHIFT) | 202
        worker_zero = _fake_worker(
            frontend_result_queues=[_CapQueue(key), _CapQueue(key)],
            _results={cid2: object(), cid3: object()},
        )
        orig_pop_zero = worker_zero._pop_result

        def _pop_zero(cid: int) -> None:
            worker_zero._results.pop(cid, None)
            orig_pop_zero(cid)

        worker_zero._pop_result = _pop_zero
        wkey_zero = worker_bridge._worker_state_key(worker_zero)
        for cid in (cid2, cid3):
            worker_bridge._CLIENT_FIRST_GEN_TOKEN[(wkey_zero, cid)] = 6
            worker_bridge._CLIENT_PROMPT_LP_SENT.add((wkey_zero, cid, 0))
            worker_bridge._CLIENT_CTX_CHUNKS_SENT[(wkey_zero, cid)] = (64, 0, 2)

        def _send_zero_lane1(
            queue_obj: object,
            channel_tag: object,
            sub_tag: int,
            msg: object,
            **kwargs: object,
        ) -> int:
            del queue_obj, channel_tag, msg, kwargs
            return 0 if sub_tag == 1 else 64

        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(worker_bridge, "send_raw_proto", _send_zero_lane1)
            assert (
                worker_bridge.worker_publish_responses(
                    worker_zero, [_done_rsp(0, 201), _done_rsp(1, 202)], mode="strict"
                )
                is True
            )

        assert cid2 in worker_zero.popped and cid3 in worker_zero.popped
        assert worker_zero._results == {}
        for cid in (cid2, cid3):
            assert (wkey_zero, cid) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN
            assert (wkey_zero, cid, 0) not in worker_bridge._CLIENT_PROMPT_LP_SENT
            assert (wkey_zero, cid) not in worker_bridge._CLIENT_CTX_CHUNKS_SENT
    finally:
        worker_bridge.reset_worker_wire_state()


def test_streaming_prompt_logprobs_seq1_first_with_duplicate_ranks_does_not_misbind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming seq_idx=1 arriving first skips binding rank-2 candidate when last_entry has tied ranks."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.result import LogProbsResult, ResponseWrapper

    key = os.urandom(32)
    cap_q = _CapQueue(key)
    cid = 1601
    gen_res = types.SimpleNamespace(
        _streaming=True,
        sampling_params=_MockSamplingParams(n=2),
        _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 99]),
    )
    worker = _fake_worker(result_queue=cap_q, _results={cid: gen_res})

    # Top-2 candidates are tokens 10 (rank 1) and 200 (rank 2), and seq 0's tied out-of-topk
    # target token 100 also has rank 1 (duplicate positive rank in last_entry).
    # Seq 1's first token is 200 (the non-tied rank-2 candidate); worker_bridge must NOT bind
    # (cid, 1) -> 200, allowing codec fallback to pick the duplicated-rank target 100.
    plp_tied = [
        {10: Logprob(-0.1, 1), 99: Logprob(-2.0, 5)},
        {10: Logprob(-0.2, 1), 200: Logprob(-0.5, 2), 100: Logprob(-0.2, 1)},
    ]
    seen_first_gen: list[Optional[dict[int | tuple[int, int], int]]] = []
    orig_encode = worker_bridge.encode_step_responses_bytes

    def _spy_encode(rsps: Sequence[object], **kwargs: object) -> bytes:
        fg = kwargs.get("first_gen_token_by_client")
        seen_first_gen.append(dict(fg) if isinstance(fg, dict) else None)
        return orig_encode(rsps, **kwargs)

    worker_bridge.reset_worker_wire_state()
    try:
        chunk1_seq1 = ResponseWrapper(
            ZmqStepResponse(
                client_id=cid,
                request_id=cid,
                result=ZmqStepResult(
                    sequence_index=1,
                    is_final=False,
                    is_request_done=False,
                    output_token_ids=[[200]],
                ),
            ),
            LogProbsResult(prompt=plp_tied),
            None,
        )
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(worker_bridge, "encode_step_responses_bytes", _spy_encode)
            assert (
                worker_bridge.worker_publish_responses(worker, [chunk1_seq1], mode="strict") is True
            )

        assert seen_first_gen == [None]
        _, _, payload = unpack_raw_frame(cap_q.sent[-1], key)
        dec = decode_step_frame(pb.session_pb2.ServerMessage.FromString(payload))[0]
        assert dec.result is not None and dec.result.prompt_logprobs is not None
        assert dec.result.prompt_logprobs["ids"] == [99, 100]
        last_entry = dec.result.prompt_logprobs["entries"][-1]
        assert 100 in last_entry and last_entry[100].rank == 1
        assert 200 in last_entry and last_entry[200].rank == 2
    finally:
        worker_bridge.reset_worker_wire_state()


def test_send_raw_proto_warns_when_request_sender_lacks_on_drop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """send_raw_proto logs a warning when falling back from a request_sender without on_drop."""
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.executor.zmq_wire.worker_bridge import send_raw_proto

    key = os.urandom(32)
    q = _CapQueue(key)
    sent_frames: list[object] = []
    warnings_logged: list[str] = []

    class _LegacySender:
        def send(self, frame: object) -> bool:
            sent_frames.append(frame)
            return True

    monkeypatch.setattr(
        worker_bridge.logger,
        "warning",
        lambda msg, *args: warnings_logged.append(str(msg) % args if args else str(msg)),
    )
    nbytes = send_raw_proto(
        q,
        ChannelTag.CLIENT_MESSAGE,
        0,
        b"payload",
        strict=True,
        request_sender=_LegacySender(),
        on_drop=lambda: None,
    )

    assert nbytes > 0
    assert len(sent_frames) == 1
    assert any("on_drop" in msg for msg in warnings_logged)


def test_worker_publish_post_send_stat_error_does_not_rollback_seq_or_unlink_shm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure in _bump_stat after zmq_q.send_raw must not roll back frame seq or unlink SHM."""
    import pathlib

    from google.protobuf.message import Message as ProtoMessage

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    q = _CapQueue(key)
    worker = _fake_worker(result_queue=q)

    # Exceed the 256 KiB inline tensor threshold so encode_step_responses_bytes writes SHM.
    big_logits = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 70000),
        data=b"\x00" * (70000 * 4),
    )
    rsp = ZmqStepResponse(
        client_id=1701,
        request_id=1701,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[42]],
            finish_reasons=[ZmqFinishReason.END_ID],
            generation_logits=big_logits,
        ),
    )

    created_shm: list[pathlib.Path] = []
    orig_write = wc.write_shm_bytes

    def _recording_write(data: bytes) -> ProtoMessage:
        loc = orig_write(data)
        created_shm.append(wc._shm_path_for_name(loc.name))
        return loc

    def _failing_bump_stat(field: object, delta: int = 1) -> None:
        del field, delta
        raise RuntimeError("simulated post-send stat failure")

    worker_bridge.reset_worker_wire_state()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(wc, "write_shm_bytes", _recording_write)
            mp.setattr(worker_bridge, "_bump_stat", _failing_bump_stat)
            assert worker_bridge.worker_publish_responses(worker, [rsp], mode="strict") is True

        assert len(q.sent) == 1
        assert worker_bridge._WORKER_FRAME_SEQ.get(0) == 1
        assert created_shm and all(p.exists() for p in created_shm)
    finally:
        for p in created_shm:
            if p.exists():
                p.unlink()
        worker_bridge.reset_worker_wire_state()


def test_refuse_unsupported_response_handles_none_client_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_refuse_unsupported_response skips abort/refused_ids when client_id is None."""
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    q = _CapQueue(key)
    aborted: list[object] = []
    released: list[object] = []
    worker = _fake_worker(result_queue=q, abort_request=aborted.append)

    @dataclasses.dataclass
    class _NoneClientRsp:
        client_id: Optional[int]
        request_id: int
        result: ZmqStepResult

        def has_error(self) -> bool:
            return False

    rsp = _NoneClientRsp(
        client_id=None,
        request_id=1702,
        result=ZmqStepResult(is_final=False, is_request_done=False, output_token_ids=[[1]]),
    )

    worker_bridge.reset_worker_wire_state()
    try:
        helpers = worker_bridge._get_publish_helpers()
        patched_helpers = dataclasses.replace(helpers, release_undelivered_response=released.append)
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", patched_helpers)
            err = worker_bridge._refuse_unsupported_response(worker, rsp, "unsupported payload")

        assert isinstance(err, ErrorResponse)
        assert err.client_id == 0
        assert err.request_id == 1702
        assert "unsupported payload" in err.error_msg
        assert aborted == []
        assert None not in worker._refused_client_ids
        assert released == [rsp]
    finally:
        worker_bridge.reset_worker_wire_state()


def test_build_native_sampling_params_rejects_empty_stop_bad_and_invalid_guided() -> None:
    """_build_native_sampling_params rejects empty stop/bad sequences, empty choice, and json_object=False."""
    from tensorrt_llm.executor.zmq_wire.codec import DecodedRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import _build_native_sampling_params

    def _dreq(
        *,
        stop: Optional[dict[str, object]] = None,
        guided: Optional[dict[str, object]] = None,
    ) -> DecodedRequest:
        return DecodedRequest(
            handle=1703,
            request_id="1703",
            prompt_tokens=[1, 2],
            encoder_input_tokens=[],
            streaming=False,
            queue_age_us=None,
            sampling={},
            stop=stop if stop is not None else {"max_tokens": 4},
            output={},
            guided=guided,
            lora=None,
            logits_processors=[],
            sched=None,
            trace=None,
            kv=None,
            mm=None,
        )

    with pytest.raises(ValueError, match="Stop sequence must not be empty"):
        _build_native_sampling_params(_dreq(stop={"sequences": [[10], []]}))

    with pytest.raises(ValueError, match="Bad word sequence must not be empty"):
        _build_native_sampling_params(_dreq(stop={"bad_sequences": [[10], []]}))

    with pytest.raises(ValueError, match="at least one choice"):
        _build_native_sampling_params(_dreq(guided={"kind": "choice", "choices": []}))

    with pytest.raises(ValueError, match="json_object=True"):
        _build_native_sampling_params(_dreq(guided={"kind": "json_object", "value": False}))

    sp_json = _build_native_sampling_params(_dreq(guided={"kind": "json_object", "value": True}))
    assert sp_json.guided_decoding is not None
    assert sp_json.guided_decoding.json_object is True


def test_worker_publish_multi_frontend_rejects_out_of_range_lane_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out-of-range frontend_lane_index raises ValueError in both auto pre-check and main loop."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    q0 = _CapQueue(key)
    q1 = _CapQueue(key)
    worker = _fake_worker(frontend_result_queues=[q0, q1])
    rsp = ZmqStepResponse(
        client_id=1704,
        request_id=1704,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[42]],
            finish_reasons=[ZmqFinishReason.END_ID],
        ),
    )

    worker_bridge.reset_worker_wire_state()
    try:
        base_helpers = worker_bridge._get_publish_helpers()
        for bad_fid in (-1, 2):
            bad_helpers = dataclasses.replace(
                base_helpers,
                frontend_lane_index=lambda _cid, _num_lanes, _fid=bad_fid: _fid,
            )
            with monkeypatch.context() as mp:
                mp.setattr(worker_bridge, "_PUBLISH_HELPERS", bad_helpers)
                mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
                for mode in ("auto", "strict"):
                    with pytest.raises(
                        ValueError,
                        match=rf"frontend lane index {bad_fid} out of range for 2 lanes",
                    ):
                        worker_bridge.worker_publish_responses(worker, [rsp], mode=mode)
    finally:
        worker_bridge.reset_worker_wire_state()


def test_worker_publish_auto_mode_missing_hmac_after_precheck_rolls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In auto mode, losing a lane's hmac_key after pre-check rolls back seq and unlinks SHM."""
    import pathlib

    from google.protobuf.message import Message as ProtoMessage

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    class _MutableKeyQueue:
        def __init__(self, hmac_key: Optional[bytes]) -> None:
            self.hmac_key: Optional[bytes] = hmac_key
            self.sent: list[bytes] = []

        def send_raw(self, raw: bytes) -> None:
            self.sent.append(raw)

    key = os.urandom(32)
    q0 = _MutableKeyQueue(key)
    q1 = _MutableKeyQueue(key)
    cid = (1 << FRONTEND_ID_SHIFT) | 1705
    worker = _fake_worker(frontend_result_queues=[q0, q1], _results={cid: object()})
    orig_pop = worker._pop_result

    def _pop_result(done_cid: int) -> None:
        worker._results.pop(done_cid, None)
        orig_pop(done_cid)

    worker._pop_result = _pop_result

    big_logits = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 70000),
        data=b"\x00" * (70000 * 4),
    )
    rsp = ZmqStepResponse(
        client_id=cid,
        request_id=cid,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[42]],
            finish_reasons=[ZmqFinishReason.END_ID],
            generation_logits=big_logits,
        ),
    )

    created_shm: list[pathlib.Path] = []
    orig_write = wc.write_shm_bytes

    def _recording_write(data: bytes) -> ProtoMessage:
        loc = orig_write(data)
        created_shm.append(wc._shm_path_for_name(loc.name))
        return loc

    def _wrap_and_clear_hmac(_w: object, r: object) -> object:
        # Clear lane 1's hmac_key after the auto-mode pre-check has passed.
        q1.hmac_key = None
        return r

    worker_bridge.reset_worker_wire_state()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", _wrap_and_clear_hmac)
            mp.setattr(wc, "write_shm_bytes", _recording_write)
            assert worker_bridge.worker_publish_responses(worker, [rsp], mode="auto") is True

        assert q0.sent == []
        assert q1.sent == []
        assert worker_bridge._WORKER_FRAME_SEQ.get(1) is None
        assert worker_bridge._WORKER_ITER_COUNTER == 0
        assert created_shm and all(not p.exists() for p in created_shm)
        assert cid in worker.popped
        assert worker._results == {}

        # Strict mode still raises StrictProtoWireError when hmac_key is missing.
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(wc, "write_shm_bytes", _recording_write)
            with pytest.raises(StrictProtoWireError, match="hmac_key"):
                worker_bridge.worker_publish_responses(worker, [rsp], mode="strict")
        assert all(not p.exists() for p in created_shm)
    finally:
        for p in created_shm:
            if p.exists():
                p.unlink()
        worker_bridge.reset_worker_wire_state()


def test_decode_and_reconstruct_catches_overflow_and_struct_error_and_unlinks_shm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_decode_and_reconstruct_or_error catches OverflowError and struct.error and unlinks SHM."""
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    # Case 1: OverflowError during reconstruction (e.g. out-of-range timedelta) still unlinks SHM.
    live_loc1 = wc.write_shm_bytes(b"\x00" * 16)
    live_path1 = wc._shm_path_for_name(live_loc1.name)
    req_overflow = pb.request_pb2.Request(
        handle=1801, request_id="overflow-dur", prompt_tokens=[1, 2]
    )
    req_overflow.stop.max_tokens = 4
    rng = req_overflow.kv.retention.ranges.add()
    rng.token_start = 0
    rng.priority = 35
    rng.duration_ms = 1000
    req_overflow.mm.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    mi1 = req_overflow.mm.model_inputs.add(path="image.tensor")
    mi1.tensor.dtype = pb.common_pb2.DTYPE_F32
    mi1.tensor.shape.extend([4])
    mi1.tensor.shm.CopyFrom(live_loc1)

    # Case 2: struct.error during decode_request_proto still unlinks referenced SHM.
    live_loc2 = wc.write_shm_bytes(b"\x00" * 16)
    live_path2 = wc._shm_path_for_name(live_loc2.name)
    req_struct = pb.request_pb2.Request(handle=1802, request_id="bad-struct", prompt_tokens=[1, 2])
    req_struct.stop.max_tokens = 4
    req_struct.mm.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    mi2 = req_struct.mm.model_inputs.add(path="image.tensor")
    mi2.tensor.dtype = pb.common_pb2.DTYPE_F32
    mi2.tensor.shape.extend([4])
    mi2.tensor.shm.CopyFrom(live_loc2)

    try:
        orig_decode = worker_bridge.decode_request_proto

        def _decode_with_overflow_duration(req: object, *, unlink_shm: bool = True) -> object:
            dreq = orig_decode(req, unlink_shm=unlink_shm)
            dreq.kv["retention"]["ranges"][0]["duration_ms"] = 2**62
            return dreq

        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "decode_request_proto", _decode_with_overflow_duration)
            err_overflow = worker_bridge._decode_and_reconstruct_or_error(req_overflow, worker=None)
        assert isinstance(err_overflow, ErrorResponse)
        assert err_overflow.client_id == 1801
        assert not live_path1.exists()

        def _raise_struct_error(_req: object, *, unlink_shm: bool = True) -> object:
            del _req, unlink_shm
            raise struct.error("unpack requires a buffer of 4 bytes")

        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "decode_request_proto", _raise_struct_error)
            err_struct = worker_bridge._decode_and_reconstruct_or_error(req_struct, worker=None)
        assert isinstance(err_struct, ErrorResponse)
        assert err_struct.client_id == 1802
        assert "unpack" in err_struct.error_msg
        assert not live_path2.exists()
    finally:
        for p in (live_path1, live_path2):
            if p.exists():
                p.unlink()


def test_reconstruct_generation_request_rejects_unknown_kv_transfer_mode() -> None:
    """_reconstruct_generation_request raises ValueError for an unknown KvTransferMode value."""
    from tensorrt_llm.executor.zmq_wire.codec import DecodedRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import _reconstruct_generation_request

    dreq = DecodedRequest(
        handle=1803,
        request_id="1803",
        prompt_tokens=[1, 2],
        encoder_input_tokens=[],
        streaming=False,
        queue_age_us=None,
        sampling={},
        stop={"max_tokens": 4},
        output={},
        guided=None,
        lora=None,
        logits_processors=[],
        sched=None,
        trace=None,
        kv={"retention": {"transfer_mode": 99}},
        mm=None,
    )
    with pytest.raises(ValueError, match="Unsupported KvTransferMode enum value: 99"):
        _reconstruct_generation_request(dreq)


def test_submit_batch_decode_clears_stale_client_streaming_caches() -> None:
    """Decoding a new SubmitBatch request clears stale per-client caches for a reused handle."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    cid = 1804
    other_cid = 1805
    worker = _fake_worker(result_queue=_CapQueue(key))

    worker_bridge.reset_worker_wire_state()
    try:
        wkey = worker_bridge._worker_state_key(worker)
        worker_bridge._CLIENT_PROMPT_LP_SENT.add((wkey, cid, 0))
        worker_bridge._CLIENT_CTX_CHUNKS_SENT[(wkey, cid)] = (128, 0, 1)
        worker_bridge._CLIENT_FIRST_GEN_TOKEN[(wkey, cid)] = 77
        # Unrelated client entry on the same worker must remain untouched.
        worker_bridge._CLIENT_PROMPT_LP_SENT.add((wkey, other_cid, 0))
        worker_bridge._CLIENT_CTX_CHUNKS_SENT[(wkey, other_cid)] = (64, 0, 1)
        worker_bridge._CLIENT_FIRST_GEN_TOKEN[(wkey, other_cid)] = 88

        cmsg = encode_generation_requests([_real_generation_request(client_id=cid)])
        raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cmsg.SerializeToString(), key)
        rebuilt = worker_bridge.worker_decode_raw_frame(raw, key, worker=worker)
        assert len(rebuilt) == 1
        assert isinstance(rebuilt[0], GenerationRequest) and rebuilt[0].id == cid

        assert (wkey, cid, 0) not in worker_bridge._CLIENT_PROMPT_LP_SENT
        assert (wkey, cid) not in worker_bridge._CLIENT_CTX_CHUNKS_SENT
        assert (wkey, cid) not in worker_bridge._CLIENT_FIRST_GEN_TOKEN
        assert (wkey, other_cid, 0) in worker_bridge._CLIENT_PROMPT_LP_SENT
        assert worker_bridge._CLIENT_CTX_CHUNKS_SENT.get((wkey, other_cid)) == (64, 0, 1)
        assert worker_bridge._CLIENT_FIRST_GEN_TOKEN.get((wkey, other_cid)) == 88
    finally:
        worker_bridge.reset_worker_wire_state()


def test_worker_publish_auto_falls_back_for_multiseq_non_final_serialized_unsupported_cpp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In auto mode, multi-seq serialized non-final LlmResult with unsupported cpp falls back."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    key = os.urandom(32)
    cap_q = _CapQueue(key)
    cid = 1806
    gen_res = types.SimpleNamespace(
        _streaming=True,
        sampling_params=_MockSamplingParams(n=2),
    )
    worker = _fake_worker(result_queue=cap_q, _results={cid: gen_res})

    class _SerializedMultiSeqCppResult:
        def __init__(self) -> None:
            self._result: bytes | object = b"serialized-cpp-bytes"
            self.is_final = False
            self.is_request_done = False
            self.first_gen_log_probs = [[{42: Logprob(-0.2, 1)}]]
            self._payload = types.SimpleNamespace(
                output_token_ids=[[42]],
                finish_reasons=[ZmqFinishReason.END_ID],
                sequence_index=0,
                is_sequence_final=True,
                context_phase_params=types.SimpleNamespace(
                    first_gen_tokens=[42],
                    req_id=cid,
                    opaque_state=b"\x01",
                ),
                request_perf_metrics=None,
            )

        def get_result(self) -> object:
            return self._payload

        def deserialize(self) -> None:
            self._result = self._payload

        def __getattr__(self, item: str) -> object:
            return getattr(self._result, item)

    @dataclasses.dataclass
    class _SerializedRsp:
        client_id: int
        request_id: int
        result: _SerializedMultiSeqCppResult
        error_msg: Optional[str] = None

        def has_error(self) -> bool:
            return self.error_msg is not None

    rsp = _SerializedRsp(client_id=cid, request_id=cid, result=_SerializedMultiSeqCppResult())

    worker_bridge.reset_worker_wire_state()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            assert worker_bridge.worker_publish_responses(worker, [rsp], mode="auto") is False
        assert cap_q.sent == []
        assert isinstance(rsp.result._result, bytes)
    finally:
        worker_bridge.reset_worker_wire_state()


def test_worker_publish_empty_responses_returns_true_without_bumping_stats() -> None:
    """Empty idle-tick response batches return True without bumping fallbacks or iter counter."""
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    worker = _fake_worker(result_queue=_CapQueue(os.urandom(32)))
    worker_bridge.reset_global_wire_stats()
    worker_bridge.reset_worker_wire_state()
    try:
        assert (
            worker_bridge.worker_publish_responses(worker, [], mode="auto", enable_postproc=True)
            is True
        )
        assert worker_bridge.get_global_wire_stats()["pickle_fallbacks"] == 0
        assert worker_bridge._WORKER_ITER_COUNTER == 0
        assert worker_bridge.worker_publish_responses(worker, [], mode="strict") is True
        assert worker_bridge._WORKER_ITER_COUNTER == 0
        with pytest.raises(StrictProtoWireError, match="postprocess workers"):
            worker_bridge.worker_publish_responses(worker, [], mode="strict", enable_postproc=True)
    finally:
        worker_bridge.reset_global_wire_stats()
        worker_bridge.reset_worker_wire_state()


def test_unpack_raw_frame_skip_verify_hmac_avoids_duplicate_hashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """verify_hmac=False skips redundant HMAC-SHA256 verification for already-authenticated frames."""
    import hmac as _hmac

    from tensorrt_llm.executor.zmq_wire import transport as transport_mod
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        decode_profile_ack_raw_frame,
        encode_profile_ack_payload,
        worker_decode_raw_frame,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    key = os.urandom(32)
    req_frame = pack_raw_frame(
        ChannelTag.CLIENT_MESSAGE,
        0,
        encode_cancel_batch([7]).SerializeToString(),
        key,
    )
    rsp_frame = pack_raw_frame(
        ChannelTag.SERVER_MESSAGE,
        0,
        encode_step_responses(
            [
                ZmqStepResponse(
                    client_id=7,
                    request_id=7,
                    result=ZmqStepResult(
                        output_token_ids=[[11]], is_final=True, is_request_done=True
                    ),
                )
            ],
            frame_seq=1,
        ).SerializeToString(),
        key,
    )
    ack_sub, ack_payload = encode_profile_ack_payload("start", None)
    ack_frame = pack_raw_frame(ChannelTag.CONTROL_RESPONSE, ack_sub, ack_payload, key)

    hmac_calls = 0
    orig_hmac_new = _hmac.new

    def _counting_hmac(*args: object, **kwargs: object) -> object:
        nonlocal hmac_calls
        hmac_calls += 1
        return orig_hmac_new(*args, **kwargs)

    monkeypatch.setattr(transport_mod.hmac, "new", _counting_hmac)

    # verify_hmac=False performs zero HMAC recomputations while still validating header/tag/length.
    tag, sub, payload = unpack_raw_frame(req_frame, key, verify_hmac=False)
    assert tag == ChannelTag.CLIENT_MESSAGE and sub == 0 and payload
    worker_items = worker_decode_raw_frame(req_frame, key, verify_hmac=False)
    assert len(worker_items) == 1
    proxy_items = proxy_decode_raw_frame(rsp_frame, key, verify_hmac=False)
    assert proxy_items is not None and len(proxy_items) == 1
    assert decode_profile_ack_raw_frame(ack_frame, key, verify_hmac=False) == ("start", None)
    assert hmac_calls == 0

    # Default verify_hmac=True still computes and verifies HMAC.
    unpack_raw_frame(req_frame, key)
    assert hmac_calls == 1


def test_worker_publish_llm_result_avoids_getattr_for_is_request_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact LlmResult instances read __dict__ directly without invoking LlmResult.__getattr__."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    getattr_calls: list[str] = []

    class _FakeLlmResult:
        def __init__(self) -> None:
            self.is_final = True
            self.output_token_ids = [[42]]
            self.finish_reasons = [ZmqFinishReason.END_ID]
            self.sequence_index = 0
            self.decoding_iter = 1
            self.cached_tokens = 0

        def __getattr__(self, name: str) -> object:
            getattr_calls.append(name)
            raise AttributeError(name)

    key = os.urandom(32)
    cap_q = _CapQueue(key)
    cid = 1810
    worker = _fake_worker(
        result_queue=cap_q, _results={cid: types.SimpleNamespace(_streaming=False)}
    )
    rsp = types.SimpleNamespace(
        client_id=cid,
        request_id=cid,
        result=_FakeLlmResult(),
        error_msg=None,
        has_error=lambda: False,
    )

    worker_bridge.reset_worker_wire_state()
    try:
        base_helpers = worker_bridge._get_publish_helpers()
        custom_helpers = dataclasses.replace(base_helpers, llm_result_cls=_FakeLlmResult)
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", custom_helpers)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            assert worker_bridge.worker_publish_responses(worker, [rsp], mode="strict") is True
        assert "is_request_done" not in getattr_calls
        assert cid in worker.popped
    finally:
        worker_bridge.reset_worker_wire_state()


def test_request_handle_presence_and_arrival_time_ns_and_cancel_all() -> None:
    """P4+J8: missing handle rejected, handle=0 accepted, arrival_time_ns & CancelBatch(all=True)."""
    import datetime

    from tensorrt_llm.executor.request import CancellingRequest, GenerationRequest
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.executor.zmq_wire.codec import decode_request_proto
    from tensorrt_llm.sampling_params import SamplingParams

    # 1. Missing Request.handle rejected while explicit handle=0 is accepted.
    req_missing_handle = pb.request_pb2.Request(request_id="no-handle", prompt_tokens=[1, 2])
    req_missing_handle.stop.max_tokens = 4
    assert not req_missing_handle.HasField("handle")
    with pytest.raises(ValueError, match="handle"):
        decode_request_proto(req_missing_handle)

    req_zero_handle = pb.request_pb2.Request(handle=0, request_id="handle-0", prompt_tokens=[1, 2])
    req_zero_handle.stop.max_tokens = 4
    assert req_zero_handle.HasField("handle")
    dec_zero = decode_request_proto(req_zero_handle)
    assert dec_zero.handle == 0

    # 2. Request.arrival_time_ns roundtrips proxy arrival timestamp into worker GenerationRequest.
    key = os.urandom(32)
    arr_td = datetime.timedelta(seconds=1234.567891)
    req_arr = GenerationRequest(
        [10, 20, 30],
        sampling_params=SamplingParams(max_tokens=4, return_perf_metrics=True),
        arrival_time=arr_td,
    ).set_id(1901)
    cmsg = encode_generation_requests([req_arr], strict=True)
    pb_req = cmsg.submit_batch.requests[0]
    assert pb_req.HasField("arrival_time_ns")
    assert pb_req.arrival_time_ns == int(round(arr_td.total_seconds() * 1e9))
    dec_arr = decode_request_proto(pb_req)
    assert dec_arr.arrival_time_ns == pb_req.arrival_time_ns

    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cmsg.SerializeToString(), key)
    (rebuilt,) = worker_bridge.worker_decode_raw_frame(raw, key, strict=True)
    assert isinstance(rebuilt, GenerationRequest)
    assert isinstance(rebuilt.arrival_time, datetime.timedelta)
    assert rebuilt.arrival_time.total_seconds() == pytest.approx(arr_td.total_seconds(), abs=1e-6)

    # 3. CancelBatch(all=True) with empty cancels[] cancels all active requests on worker.
    cancel_all_msg = encode_cancel_batch(
        handles=(),
        all_flag=True,
        all_reason=pb.common_pb2.CANCEL_REASON_SHUTDOWN,
        consumed_frame_seq=3,
    )
    cancel_raw = pack_raw_frame(
        ChannelTag.CLIENT_MESSAGE, 0, cancel_all_msg.SerializeToString(), key
    )
    fake_w = _fake_worker(
        _results={101: object(), 202: object()},
        _client_id_to_request_id={202: 2002, 303: 3003},
    )
    cancels = worker_bridge.worker_decode_raw_frame(cancel_raw, key, worker=fake_w, strict=True)
    assert all(isinstance(c, CancellingRequest) for c in cancels)
    assert {int(c.id) for c in cancels} == {101, 202, 303}


def test_intermediate_streaming_metrics_and_large_prompt_logprobs_shm_offload() -> None:
    """P5+J9: non-final avg_decoded_tokens_per_iter + StepMetrics; large prompt_logprobs SHM offload."""
    # 1. Non-final streaming row with ONLY avg_decoded_tokens_per_iter carries hot column, no RowExtra.
    rsp_hot_only = ZmqStepResponse(
        client_id=1910,
        request_id=1910,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[42]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            avg_decoded_tokens_per_iter=1.75,
        ),
    )
    smsg_hot = encode_step_responses([rsp_hot_only], frame_seq=1)
    assert len(smsg_hot.frame.extras) == 0
    (wire_hot,) = wc.decode_frame(smsg_hot.frame, backend="python")
    assert wire_hot.extra is None
    assert wire_hot.avg_decoded_tokens_per_iter == pytest.approx(1.75)
    (dec_hot,) = decode_step_frame(smsg_hot, prefer_torch=False)
    assert dec_hot.result is not None
    assert dec_hot.result.avg_decoded_tokens_per_iter == pytest.approx(1.75)

    # 2. Non-final streaming row with request_perf_metrics & spec_dec_totals uses RowExtra.step_metrics.
    rsp_step_metrics = ZmqStepResponse(
        client_id=1911,
        request_id=1911,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[43, 44]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            avg_decoded_tokens_per_iter=2.0,
            request_perf_metrics={
                "host_accept_ns": 5_000_000_000,
                "first_scheduled_us": 100,
                "first_token_us": 250,
                "first_iter": 1,
                "last_iter": 3,
            },
            per_pos_drafted=[3, 2],
            per_pos_accepted=[2, 1],
            spec_dec_totals=(3, 5),
        ),
    )
    smsg_step = encode_step_responses([rsp_step_metrics], frame_seq=2)
    (wire_step,) = wc.decode_frame(smsg_step.frame, backend="python")
    assert wire_step.extra is not None
    assert require_row_extra(wire_step).HasField("step_metrics")
    assert not require_row_extra(wire_step).HasField("final_info")
    assert require_row_extra(wire_step).step_metrics.HasField("timing")
    assert require_row_extra(wire_step).step_metrics.HasField("spec")
    assert wire_step.avg_decoded_tokens_per_iter == pytest.approx(2.0)

    (dec_step,) = decode_step_frame(smsg_step, prefer_torch=False)
    assert dec_step.result is not None
    assert dec_step.result.avg_decoded_tokens_per_iter == pytest.approx(2.0)
    assert dec_step.result.per_pos_drafted == [3, 2]
    assert dec_step.result.per_pos_accepted == [2, 1]
    assert dec_step.result.spec_dec_totals == (3, 5)
    assert isinstance(dec_step.result.request_perf_metrics, dict)
    assert dec_step.result.request_perf_metrics["first_scheduled_us"] == 100
    assert dec_step.result.request_perf_metrics["first_token_us"] == 250
    assert "last_token_us" not in dec_step.result.request_perf_metrics

    # 3. Large prompt_logprobs honors max_inline_bytes for SHM offload when encoding step responses.
    plp_entries = [{100 + i: ZmqLogprob(logprob=-0.1 * (i + 1), rank=1)} for i in range(32)]
    plp_ids = [100 + i for i in range(32)]
    rsp_plp = ZmqStepResponse(
        client_id=1912,
        request_id=1912,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            row_flags=wc.ROW_FLAG_FIRST_ROW,
            output_token_ids=[[999]],
            finish_reasons=[ZmqFinishReason.END_ID],
            prompt_logprobs={"entries": plp_entries, "ids": plp_ids, "start": 0},
        ),
    )
    smsg_plp = encode_step_responses(
        [rsp_plp],
        frame_seq=3,
        tensor_delivery=(pb.common_pb2.TENSOR_DELIVERY_SHM,),
        max_inline_bytes=16,
    )
    plp_proto = smsg_plp.frame.extras[0].prompt_info.prompt_logprobs
    assert plp_proto.WhichOneof("payload_ref") == "shm"
    shm_path: Path = wc._shm_path_for_name(plp_proto.shm.name)
    assert shm_path.exists()
    try:
        (dec_plp,) = decode_step_frame(smsg_plp, unlink_shm=True, prefer_torch=False)
        assert dec_plp.result is not None
        assert dec_plp.result.prompt_logprobs is not None
        assert dec_plp.result.prompt_logprobs["ids"] == plp_ids
        assert len(dec_plp.result.prompt_logprobs["entries"]) == 32
        assert not shm_path.exists()
    finally:
        shm_path.unlink(missing_ok=True)


def test_out_of_topk_dict_key_order_in_prompt_and_frame_decoders() -> None:
    """Prompt decoder keeps rank order (out-of-top-k target last); frame decoder keeps sampled token first."""
    # 1. decode_prompt_logprobs: top-k in rank order, out-of-top-k target appended last.
    plp_entry = {
        10: ZmqLogprob(logprob=-0.2, rank=1),
        20: ZmqLogprob(logprob=-0.6, rank=2),
        500: ZmqLogprob(logprob=-3.5, rank=8),
    }
    plp_msg = encode_prompt_logprobs([plp_entry], [500])
    dec_plp = decode_prompt_logprobs(plp_msg)
    plp_dict = dec_plp["entries"][0]
    assert isinstance(plp_dict, dict)
    assert list(plp_dict.keys()) == [10, 20, 500]
    assert plp_dict[500].logprob == pytest.approx(-3.5) and plp_dict[500].rank == 8

    # 2. _decode_frame_rows (via decode_step_frame): sampled token remains first dict key.
    row = wc.FrameRow(
        handle=1920,
        seq=0,
        tokens=[500],
        row_flags=wc.ROW_FLAG_HAS_LOGPROBS,
        lp_sampled=[-3.5],
        lp_rank=[8],
        lp_topk=[[(10, -0.2), (20, -0.6)]],
    )
    frame = wc.encode_frame([row], frame_seq=1, backend="python")
    (dec_rsp,) = decode_step_frame(pb.session_pb2.ServerMessage(frame=frame), prefer_torch=False)
    assert dec_rsp.result is not None and dec_rsp.result.log_probs is not None
    row_dict = dec_rsp.result.log_probs[0][0]
    assert isinstance(row_dict, dict)
    assert list(row_dict.keys()) == [500, 10, 20]
    assert row_dict[500].logprob == pytest.approx(-3.5) and row_dict[500].rank == 8


def test_empty_multidim_and_scalar_bf16_tensors_and_cuda_ipc_refcounter_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """J6: (0, 3) empty tensor, 0-D bfloat16 tensor roundtrip, and CUDA IPC refcounter release."""
    import numpy as np

    # 1. Empty multi-dim (0, 3) numpy tensor roundtrip.
    empty_np = np.empty((0, 3), dtype=np.float32)
    dt_np, shape_np, raw_np = wc.tensor_to_raw_bytes(empty_np)
    assert shape_np == [0, 3] and raw_np == b""
    rt_np = wc.raw_bytes_to_tensor(dt_np, shape_np, raw_np, prefer_torch=False)
    assert tuple(rt_np.shape) == (0, 3) and rt_np.dtype == np.float32

    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None:
        # Empty multi-dim (0, 3) torch tensor roundtrip.
        empty_t = torch.empty((0, 3), dtype=torch.bfloat16)
        dt_e, shape_e, raw_e = wc.tensor_to_raw_bytes(empty_t)
        assert shape_e == [0, 3] and raw_e == b""
        rt_e = wc.raw_bytes_to_tensor(dt_e, shape_e, raw_e, prefer_torch=True)
        assert tuple(rt_e.shape) == (0, 3) and rt_e.dtype == torch.bfloat16

        # 0-D scalar bfloat16 torch tensor roundtrip.
        scalar_bf16 = torch.tensor(1.5, dtype=torch.bfloat16)
        dt_s, shape_s, raw_s = wc.tensor_to_raw_bytes(scalar_bf16)
        assert shape_s == [] and len(raw_s) == 2
        rt_s = wc.raw_bytes_to_tensor(dt_s, shape_s, raw_s, prefer_torch=True)
        assert tuple(rt_s.shape) == () and rt_s.dtype == torch.bfloat16
        assert float(rt_s.item()) == pytest.approx(1.5)

        # make_cuda_ipc_ref returns None cleanly when raw CUDA IPC export fails (no event leak).
        import types

        class _FakeCudaDeviceCtx:
            def __init__(self, idx: int) -> None:
                self.idx = idx

            def __enter__(self) -> None:
                return None

            def __exit__(self, *_args: object) -> None:
                return None

        class _FakeCudaTensor:
            is_cuda = True
            dtype = "torch.float32"
            shape = (4,)
            device = types.SimpleNamespace(index=0)

            def detach(self) -> "_FakeCudaTensor":
                return self

            def contiguous(self) -> "_FakeCudaTensor":
                return self

            def numel(self) -> int:
                return 4

            def element_size(self) -> int:
                return 4

            def data_ptr(self) -> int:
                return 0x10008

        class _FailingIpcBackend:
            def get_address_range(self, _ptr: int) -> tuple[int, int]:
                raise RuntimeError("CUDA IPC unavailable on CPU")

        monkeypatch.setattr(torch.cuda, "device", _FakeCudaDeviceCtx)
        monkeypatch.setattr(wc, "_CUDA_IPC", _FailingIpcBackend())
        assert wc.make_cuda_ipc_ref(_FakeCudaTensor()) is None

        # Fail after the runtime records the event, while it exports the handle.
        from unittest.mock import Mock, call

        event = object()
        runtime = Mock()
        runtime.cudaError_t.cudaSuccess = 0
        runtime.cudaEventCreateWithFlags.return_value = (0, event)
        runtime.cudaEventRecord.return_value = (0,)
        runtime.cudaIpcGetEventHandle.return_value = (1, None)
        backend = wc._CudaIpcBackend()
        backend._mode = "cuda_bindings"
        backend._cudart = runtime
        monkeypatch.setattr(backend, "get_address_range", lambda ptr: (ptr, 16))
        monkeypatch.setattr(backend, "get_mem_handle", lambda _ptr: bytes(64))
        monkeypatch.setattr(wc, "_CUDA_IPC", backend)
        stream = types.SimpleNamespace(cuda_stream=7)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _idx: stream)

        assert wc.make_cuda_ipc_ref(_FakeCudaTensor()) is None
        flags = wc._CUDA_EVENT_DISABLE_TIMING | wc._CUDA_EVENT_INTERPROCESS
        assert runtime.mock_calls == [
            call.cudaEventCreateWithFlags(flags),
            call.cudaEventRecord(event, 7),
            call.cudaIpcGetEventHandle(event),
            call.cudaEventDestroy(event),
        ]


def test_open_cuda_ipc_ref_zero_byte_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A zero-byte budget permits only an empty tensor."""
    from unittest.mock import Mock

    import torch

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    ref = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[1],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(mem_handle=bytes(64), size=4),
    )
    with pytest.raises(ValueError, match="CUDA IPC size 4 exceeds max_bytes=0"):
        wc.open_cuda_ipc_ref(ref, max_bytes=0)

    ref.shape[0] = 0
    ref.cuda_ipc.size = 0
    with pytest.raises(ValueError, match="max_bytes=-1"):
        wc.open_cuda_ipc_ref(ref, max_bytes=-1)
    empty = Mock(return_value=torch.empty(0, dtype=torch.float32))
    monkeypatch.setattr(torch, "empty", empty)
    assert wc.open_cuda_ipc_ref(ref, max_bytes=0) is empty.return_value
    empty.assert_called_once_with((0,), dtype=torch.float32, device="cuda:0")


def test_worker_publish_responses_isolates_unexpected_per_response_encode_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """J7: auto falls back to pickle on encode error; strict fails only the offending request."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    key = os.urandom(32)

    def _make_rsp(cid: int, *, bad: bool = False) -> ZmqStepResponse:
        # log_probs length mismatch (2 entries vs 4 tokens) escapes pre-checks and raises
        # ValueError inside _extract_row_logprobs during frame encoding.
        return ZmqStepResponse(
            client_id=cid,
            request_id=cid,
            result=ZmqStepResult(
                is_final=True,
                is_request_done=True,
                output_token_ids=[[1, 2, 3, 4]] if bad else [[42]],
                log_probs=[[-0.1, -0.2]] if bad else None,
                finish_reasons=[ZmqFinishReason.END_ID],
            ),
        )

    worker_bridge.reset_worker_wire_state()
    worker_bridge.reset_global_wire_stats()
    try:
        # 1. Auto mode: falls back to pickle (returns False) without sending partial frames or
        #    popping any sibling request from worker._results.
        cap_auto = _CapQueue(key)
        w_auto = _fake_worker(result_queue=cap_auto, _results={1930: object(), 1931: object()})
        with monkeypatch.context() as mp:
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            published = worker_bridge.worker_publish_responses(
                w_auto,
                [_make_rsp(1930, bad=False), _make_rsp(1931, bad=True)],
                mode="auto",
            )
        assert published is False
        assert cap_auto.sent == []
        assert w_auto.popped == []
        assert worker_bridge.get_global_wire_stats()["pickle_fallbacks"] == 1

        # 2. Strict mode: turns ONLY the failing response into an ErrorResponse while still
        #    delivering the healthy sibling response in the frame.
        cap_strict = _CapQueue(key)
        aborted: list[int] = []
        w_strict = _fake_worker(
            result_queue=cap_strict,
            _results={1932: object(), 1933: object()},
            abort_request=aborted.append,
        )
        with monkeypatch.context() as mp:
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            published_strict = worker_bridge.worker_publish_responses(
                w_strict,
                [_make_rsp(1932, bad=False), _make_rsp(1933, bad=True)],
                mode="strict",
            )
        assert published_strict is True
        assert len(cap_strict.sent) == 1
        decoded = proxy_decode_raw_frame(cap_strict.sent[0], key)
        assert decoded is not None and len(decoded) == 2
        by_cid = {r.client_id: r for r in decoded}
        assert isinstance(by_cid[1932], ZmqStepResponse)
        assert require_step_result(by_cid[1932]).output_token_ids == [[42]]
        assert isinstance(by_cid[1933], ErrorResponse)
        assert "1933" in str(by_cid[1933].error_msg)
    finally:
        worker_bridge.reset_worker_wire_state()
        worker_bridge.reset_global_wire_stats()


def test_streaming_beam_replace_from_gen_logits_ranges_cumulative_usage_and_unknown_finish() -> (
    None
):
    """J10: streaming beam replace_from=0, monotonic gen logits ranges, usage, unknown finish row."""
    from tensorrt_llm.executor.zmq_wire.codec import encode_step_responses_bytes

    # 1a. Non-beam streaming request: monotonic generation_logits token_range in RowExtra.tensors
    #     (including on SEQ_FINAL) and cumulative prompt_tokens / completion_tokens in FinalInfo.usage.
    gen_logits_step1 = _make_f32_tensor((1, 2, 4), [float(i) for i in range(8)])
    gen_logits_step2 = _make_f32_tensor((1, 1, 4), [float(i) for i in range(4)])

    rsp_step1 = ZmqStepResponse(
        client_id=1940,
        request_id=1940,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[10, 11]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            generation_logits=gen_logits_step1,
        ),
    )
    rsp_step2 = ZmqStepResponse(
        client_id=1940,
        request_id=1940,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[12]],
            finish_reasons=[ZmqFinishReason.END_ID],
            generation_logits=gen_logits_step2,
            cached_tokens=3,
        ),
    )

    wire_1 = encode_step_responses_bytes(
        [rsp_step1],
        frame_seq=1,
        streaming_cids={1940},
        prompt_len_by_client={1940: 7},
        prior_token_counts={(1940, 0): 0},
        backend="python",
    )
    msg_1 = pb.session_pb2.ServerMessage()
    msg_1.ParseFromString(wire_1)
    (row_1,) = wc.decode_frame(msg_1.frame, backend="python")
    assert row_1.replace_from == wc.NO_REPLACE_FROM
    row_1_extra = require_row_extra(row_1)
    assert len(row_1_extra.tensors) == 1
    token_range = row_1_extra.tensors[0].token_range
    assert (token_range.begin, token_range.end) == (0, 2)

    wire_2 = encode_step_responses_bytes(
        [rsp_step2],
        frame_seq=2,
        streaming_cids={1940},
        prompt_len_by_client={1940: 7},
        prior_token_counts={(1940, 0): 2},
        backend="python",
    )
    msg_2 = pb.session_pb2.ServerMessage()
    msg_2.ParseFromString(wire_2)
    (row_2,) = wc.decode_frame(msg_2.frame, backend="python")
    assert row_2.replace_from == wc.NO_REPLACE_FROM
    row_2_extra = require_row_extra(row_2)
    # On SEQ_FINAL for streaming requests, generation_logits stays in RowExtra.tensors (not FinalInfo.tensors).
    assert len(row_2_extra.tensors) == 1
    token_range = row_2_extra.tensors[0].token_range
    assert (token_range.begin, token_range.end) == (2, 3)
    assert len(row_2_extra.final_info.tensors) == 0
    assert row_2_extra.final_info.usage.prompt_tokens == 7
    assert row_2_extra.final_info.usage.completion_tokens == 3
    assert row_2_extra.final_info.usage.cached_tokens == 3

    # 1b. Streaming beam rows emit full sequence from position 0 -> replace_from=0,
    #     completion_tokens == len(toks), and beam RowExtra.tensors token_range starts at
    #     replace_from (0) rather than prior_cnt (2).
    beam_gen_logits = _make_f32_tensor((1, 3, 4), [float(i) for i in range(12)])
    rsp_beam = ZmqStepResponse(
        client_id=1945,
        request_id=1945,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[10, 11, 12], [20, 21, 22]],
            finish_reasons=[ZmqFinishReason.END_ID, ZmqFinishReason.END_ID],
            generation_logits=beam_gen_logits,
            cached_tokens=2,
        ),
    )
    wire_beam = encode_step_responses_bytes(
        [rsp_beam],
        frame_seq=3,
        beam_cids={1945},
        streaming_cids={1945},
        prompt_len_by_client={1945: 5},
        prior_token_counts={(1945, 0): 2, (1945, 1): 2},
        backend="python",
    )
    msg_beam = pb.session_pb2.ServerMessage()
    msg_beam.ParseFromString(wire_beam)
    beam_rows = wc.decode_frame(msg_beam.frame, backend="python")
    assert len(beam_rows) == 2
    assert all(r.replace_from == 0 for r in beam_rows)
    beam_extra = require_row_extra(beam_rows[0])
    assert len(beam_extra.tensors) == 1
    token_range = beam_extra.tensors[0].token_range
    assert (token_range.begin, token_range.end) == (0, 3)
    assert require_row_extra(beam_rows[0]).final_info.usage.prompt_tokens == 5
    assert require_row_extra(beam_rows[0]).final_info.usage.completion_tokens == 3
    assert require_row_extra(beam_rows[0]).final_info.usage.cached_tokens == 2

    # 2. Unknown finish enum fails ONLY that row as an ErrorResponse, keeping sibling rows intact.
    row_unknown = wc.FrameRow(
        handle=1941,
        seq=0,
        tokens=[5],
        finish=99,
        row_flags=wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
    )
    row_good = wc.FrameRow(
        handle=1942,
        seq=0,
        tokens=[6],
        finish=pb.common_pb2.FINISH_REASON_END_ID,
        row_flags=wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
    )
    frame_mixed = wc.encode_frame([row_unknown, row_good], frame_seq=3, backend="python")
    dec_unknown, dec_good = decode_step_frame(
        pb.session_pb2.ServerMessage(frame=frame_mixed), prefer_torch=False
    )
    assert dec_unknown.client_id == 1941 and dec_unknown.has_error()
    assert "99" in str(dec_unknown.error_msg)
    assert dec_good.client_id == 1942 and not dec_good.has_error()
    assert dec_good.result is not None and dec_good.result.output_token_ids == [[6]]


def test_extract_tokens_list_handles_array_and_numpy_int32() -> None:
    """J11(a): _extract_tokens_list handles array.array('i', ...) and np.ndarray(dtype=np.int32)."""
    import array

    import numpy as np

    from tensorrt_llm.executor.zmq_wire.codec import _extract_tokens_list

    arr_i = array.array("i", [10, 20, 30])
    out_arr = _extract_tokens_list(arr_i)
    assert out_arr == [10, 20, 30]
    assert all(type(x) is int for x in out_arr)

    np_i32 = np.array([40, 50, 60], dtype=np.int32)
    out_np = _extract_tokens_list(np_i32)
    assert out_np == [40, 50, 60]
    assert all(type(x) is int for x in out_np)


def test_worker_lookup_uses_results_lock_and_distinguishes_prefill_none_from_untracked() -> None:
    """_lookup_worker_result acquires _results_lock and separates prefill-only None from untracked."""
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    class _TrackingLock:
        def __init__(self) -> None:
            self.enters = 0
            self.exits = 0

        def __enter__(self) -> "_TrackingLock":
            self.enters += 1
            return self

        def __exit__(self, _exc_type: object, _exc_val: object, _exc_tb: object) -> None:
            self.exits += 1

    class _SerializedNonFinalCppResult:
        def __init__(self, cid: int) -> None:
            self._result: bytes | object = b"serialized-cpp-bytes"
            self.is_final = False
            self.is_request_done = False
            self.first_gen_log_probs = [[{42: Logprob(-0.2, 1)}]]
            self.get_result_calls = 0
            self._payload = types.SimpleNamespace(
                output_token_ids=[[42]],
                finish_reasons=[ZmqFinishReason.END_ID],
                sequence_index=0,
                is_sequence_final=True,
                context_phase_params=types.SimpleNamespace(
                    first_gen_tokens=[42],
                    req_id=cid,
                    opaque_state=b"\x01",
                ),
                request_perf_metrics=None,
            )

        def get_result(self) -> object:
            self.get_result_calls += 1
            return self._payload

    @dataclasses.dataclass
    class _SerializedRsp:
        client_id: int
        request_id: int
        result: _SerializedNonFinalCppResult
        error_msg: Optional[str] = None

        def has_error(self) -> bool:
            return self.error_msg is not None

    cid_prefill = 1950
    cid_untracked = 1951
    cid_non_disagg = 1952
    cid_disagg = 1953

    lock = _TrackingLock()
    worker = _fake_worker(
        _results_lock=lock,
        _results={
            cid_prefill: None,
            cid_non_disagg: types.SimpleNamespace(
                _streaming=True,
                sampling_params=_MockSamplingParams(n=2),
                _generation_request=types.SimpleNamespace(
                    prompt_token_ids=[1, 2], disaggregated_params=None
                ),
            ),
            cid_disagg: types.SimpleNamespace(
                _streaming=True,
                sampling_params=_MockSamplingParams(n=2),
                _generation_request=types.SimpleNamespace(
                    prompt_token_ids=[1, 2], disaggregated_params=object()
                ),
            ),
        },
    )

    worker_bridge.reset_worker_wire_state()
    try:
        # 1. Tracked prefill-only request stored as None stays on the zero-deserialize fast path.
        res_prefill = _SerializedNonFinalCppResult(cid_prefill)
        rsp_prefill = _SerializedRsp(cid_prefill, cid_prefill, res_prefill)
        assert worker_bridge._unsupported_response_reason(worker, rsp_prefill) is None
        assert res_prefill.get_result_calls == 0
        assert lock.enters >= 1 and lock.enters == lock.exits

        # 2. Untracked client ID falls back conservatively and inspects serialized C++ state.
        enters_before = lock.enters
        res_untracked = _SerializedNonFinalCppResult(cid_untracked)
        rsp_untracked = _SerializedRsp(cid_untracked, cid_untracked, res_untracked)
        reason_untracked = worker_bridge._unsupported_response_reason(worker, rsp_untracked)
        assert reason_untracked is not None and "nested per-beam" in reason_untracked
        assert res_untracked.get_result_calls == 1
        assert lock.enters > enters_before and lock.enters == lock.exits

        # 3. Tracked non-disaggregated multi-seq request stays on the zero-deserialize fast path.
        enters_before = lock.enters
        res_non_disagg = _SerializedNonFinalCppResult(cid_non_disagg)
        rsp_non_disagg = _SerializedRsp(cid_non_disagg, cid_non_disagg, res_non_disagg)
        assert worker_bridge._unsupported_response_reason(worker, rsp_non_disagg) is None
        assert res_non_disagg.get_result_calls == 0
        assert lock.enters > enters_before and lock.enters == lock.exits

        # 4. Tracked disaggregated multi-seq request inspects and detects unsupported state.
        enters_before = lock.enters
        res_disagg = _SerializedNonFinalCppResult(cid_disagg)
        rsp_disagg = _SerializedRsp(cid_disagg, cid_disagg, res_disagg)
        reason_disagg = worker_bridge._unsupported_response_reason(worker, rsp_disagg)
        assert reason_disagg is not None and "nested per-beam" in reason_disagg
        assert res_disagg.get_result_calls == 1
        assert lock.enters > enters_before and lock.enters == lock.exits

        # 5. _is_single_sequence_request and _get_or_init_stream_state also acquire _results_lock.
        enters_before = lock.enters
        assert worker_bridge._is_single_sequence_request(worker, cid_prefill) is False
        assert lock.enters == enters_before + 1 and lock.enters == lock.exits
        wkey = worker_bridge._worker_state_key(worker)
        st = worker_bridge._get_or_init_stream_state(wkey, cid_non_disagg, worker)
        assert st.is_streaming is True and st.prompt_len == 2
        assert lock.enters == enters_before + 2 and lock.enters == lock.exits
    finally:
        worker_bridge.reset_worker_wire_state()


@pytest.mark.parametrize("exc_cls", [AttributeError, KeyError, IndexError])
def test_decode_and_reconstruct_propagates_internal_bug_exceptions_and_unlinks_shm(
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: type[Exception],
) -> None:
    """AttributeError/KeyError/IndexError propagate loudly instead of turning into ErrorResponse."""
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    live_loc = wc.write_shm_bytes(b"\x00" * 16)
    live_path = wc._shm_path_for_name(live_loc.name)
    req_proto = pb.request_pb2.Request(handle=1955, request_id="bug-exc", prompt_tokens=[1, 2])
    req_proto.stop.max_tokens = 4
    req_proto.mm.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    mi = req_proto.mm.model_inputs.add(path="image.tensor")
    mi.tensor.dtype = pb.common_pb2.DTYPE_F32
    mi.tensor.shape.extend([4])
    mi.tensor.shm.CopyFrom(live_loc)

    def _raise_internal_bug(_req: object, *, unlink_shm: bool = True) -> object:
        del _req, unlink_shm
        raise exc_cls("simulated internal bug")

    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "decode_request_proto", _raise_internal_bug)
            with pytest.raises(exc_cls, match="simulated internal bug"):
                worker_bridge._decode_and_reconstruct_or_error(req_proto, worker=None)
        assert not live_path.exists()
    finally:
        if live_path.exists():
            live_path.unlink()


def test_worker_main_skips_shutdown_sentinel_and_reset_when_publisher_join_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When await_response_thread outlives the join timeout, skip sentinel and wire reset."""
    import queue as _queue
    import threading

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor import worker as worker_mod
    from tensorrt_llm.executor.ipc import RawServeEngineFrame
    from tensorrt_llm.executor.utils import WorkerCommIpcAddrs
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.utils import ManagedThread

    key = os.urandom(32)
    sentinel_raw = RawServeEngineFrame(pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, 0, b"", key))

    def _run_case(
        *, wire_mode: str, trigger_item: object
    ) -> tuple[list[BaseException], int, int, int]:
        in_flight_entered = threading.Event()
        release_in_flight = threading.Event()
        req_inbox: _queue.Queue[object] = _queue.Queue()
        sentinel_calls = 0
        teardown_reset_calls = 0
        dump_calls = 0
        startup_resets_seen = 0

        class _OrderedIpcQueue:
            def __init__(self, *args: object, name: str = "", **kwargs: object) -> None:
                del args, kwargs
                self.name = name
                self.hmac_key = key
                self.parse_gate: object = None
                self.queue = self

            def get(self) -> object:
                return req_inbox.get(timeout=5.0)

            def send_raw(self, _data: bytes) -> None:
                return None

            def send_raw_noblock(self, _data: bytes, **_kwargs: object) -> bool:
                return True

            def notify_with_retry(self, _msg: object) -> bool:
                return True

        class _BlockingStubEngine:
            def can_enqueue_requests(self) -> bool:
                return True

            def await_responses(self, timeout: object = None) -> list[object]:
                del timeout
                in_flight_entered.set()
                release_in_flight.wait(timeout=5.0)
                return []

        class _StubWorker:
            def __init__(self, **_kwargs: object) -> None:
                self.engine = _BlockingStubEngine()
                self.result_queue: object = None
                self.postproc_queues: object = None
                self.frontend_result_queues: object = None
                self.proxy_holds_results = False
                self.enable_postprocess_parallel = False
                self._refused_client_ids: set[int] = set()
                self._results: dict[int, object] = {}
                self._error_queue: _queue.Queue[Exception] = _queue.Queue()
                self._await_response_helper = base_worker.AwaitResponseHelper(self)
                self.await_response_thread = ManagedThread(
                    self._await_response_helper,
                    error_queue=self._error_queue,
                    name="test_hung_await_response_thread",
                )

            def _has_background_error(self) -> bool:
                return False

            def _pop_result(self, _cid: int) -> None:
                return None

            def set_result_queue(self, q: object) -> None:
                self.result_queue = q
                self.await_response_thread.start()

            def block_subordinates(self) -> None:
                return None

            def __enter__(self) -> "_StubWorker":
                return self

            def __exit__(self, _exc_type: object, _exc_val: object, _exc_tb: object) -> bool:
                release_in_flight.set()
                if self.await_response_thread.is_alive():
                    self.await_response_thread.stop()
                    self.await_response_thread.join(timeout=5.0)
                return False

        class _StubComm:
            def barrier(self) -> None:
                return None

            def allgather(self, value: object) -> list[object]:
                return [value]

        orig_reset = worker_bridge.reset_worker_wire_state

        def _observed_reset(worker: object | None = None) -> None:
            nonlocal startup_resets_seen, teardown_reset_calls
            startup_resets_seen += 1
            if startup_resets_seen > 1:
                teardown_reset_calls += 1
            orig_reset(worker)

        def _observed_sentinel(*_args: object, **_kwargs: object) -> bool:
            nonlocal sentinel_calls
            sentinel_calls += 1
            return True

        def _observed_dump() -> None:
            nonlocal dump_calls
            dump_calls += 1

        addrs = WorkerCommIpcAddrs(
            request_queue_addr=("inproc://req-hung-pub", key),
            worker_init_status_queue_addr=("inproc://status-hung-pub", key),
            result_queue_addr=("inproc://res-hung-pub", key),
        )
        worker_errors: list[BaseException] = []
        worker_bridge.reset_worker_wire_state()
        try:
            with monkeypatch.context() as mp:
                mp.setenv("TLLM_ENGINE_PROTO_MODE", wire_mode)
                mp.setattr(worker_mod, "_AWAIT_RESPONSE_STOP_TIMEOUT_S", 0.05)
                mp.setattr(worker_mod, "mpi_comm", lambda: _StubComm())
                mp.setattr(worker_mod, "mpi_rank", lambda: 0)
                mp.setattr(worker_mod, "set_mpi_session_cpp", lambda _comm: None)
                mp.setattr(worker_mod, "IpcQueue", _OrderedIpcQueue)
                mp.setattr(worker_mod, "FusedIpcQueue", _OrderedIpcQueue)
                mp.setattr(worker_bridge, "reset_worker_wire_state", _observed_reset)
                mp.setattr(worker_bridge, "send_shutdown_sentinel", _observed_sentinel)
                mp.setattr(worker_bridge, "dump_wire_stats_if_configured", _observed_dump)

                def _run_worker() -> None:
                    try:
                        worker_mod.worker_main(
                            worker_queues=addrs,
                            log_level="error",
                            worker_cls=_StubWorker,
                            ready_signal="READY",
                        )
                    except BaseException as exc:
                        worker_errors.append(exc)

                wt = threading.Thread(target=_run_worker, daemon=True)
                wt.start()
                try:
                    assert in_flight_entered.wait(timeout=5.0)
                    req_inbox.put(trigger_item)
                    wt.join(timeout=5.0)
                finally:
                    release_in_flight.set()
                    if wt.is_alive():
                        req_inbox.put(sentinel_raw)
                        wt.join(timeout=5.0)
            assert not wt.is_alive()
        finally:
            worker_bridge.reset_worker_wire_state()
        return worker_errors, sentinel_calls, teardown_reset_calls, dump_calls

    # 1. Normal shutdown (raise_on_failure=True): raises RuntimeError without touching ZMQ sockets.
    errs_normal, sentinels_normal, resets_normal, dumps_normal = _run_case(
        wire_mode="strict", trigger_item=sentinel_raw
    )
    assert len(errs_normal) == 1
    assert isinstance(errs_normal[0], RuntimeError)
    assert "await_response_thread" in str(errs_normal[0])
    assert sentinels_normal == 0
    assert resets_normal == 0
    assert dumps_normal == 1

    # 2. Exception teardown (raise_on_failure=False): preserves original error and skips unsafe calls.
    errs_exc, sentinels_exc, resets_exc, dumps_exc = _run_case(
        wire_mode="auto", trigger_item="unexpected-request-item"
    )
    assert len(errs_exc) == 1
    assert isinstance(errs_exc[0], ValueError)
    assert "Unknown request type" in str(errs_exc[0])
    assert sentinels_exc == 0
    assert resets_exc == 0
    assert dumps_exc == 1


def test_worker_publish_recovers_from_shm_oserror_in_auto_and_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OSError (e.g. ENOSPC) during SHM write falls back cleanly in auto and isolates in strict."""
    import errno
    import pathlib

    from google.protobuf.message import Message as ProtoMessage

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    key = os.urandom(32)
    # Both tensors exceed the 256 KiB inline threshold so both hit write_shm_bytes;
    # the larger tensor triggers simulated ENOSPC deterministically.
    good_logits = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 66560),
        data=b"\x00" * (66560 * 4),
    )
    bad_logits = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 80000),
        data=b"\x00" * (80000 * 4),
    )

    def _make_rsp(cid: int, logits: RawTensor) -> ZmqStepResponse:
        return ZmqStepResponse(
            client_id=cid,
            request_id=cid,
            result=ZmqStepResult(
                is_final=True,
                is_request_done=True,
                output_token_ids=[[42]],
                finish_reasons=[ZmqFinishReason.END_ID],
                generation_logits=logits,
            ),
        )

    created_paths: list[pathlib.Path] = []
    orig_write = wc.write_shm_bytes

    def _enospc_on_large_write(
        data: bytes | bytearray | memoryview, *, prefix: str = "trtllm_se_"
    ) -> ProtoMessage:
        if len(memoryview(data).cast("B")) >= 300_000:
            raise OSError(errno.ENOSPC, "No space left on device: /dev/shm/trtllm_se_secret")
        loc = orig_write(data, prefix=prefix)
        created_paths.append(wc._shm_path_for_name(loc.name))
        return loc

    def _enospc_always(
        data: bytes | bytearray | memoryview, *, prefix: str = "trtllm_se_"
    ) -> ProtoMessage:
        del data, prefix
        raise OSError(errno.ENOSPC, "No space left on device: /dev/shm/trtllm_se_secret")

    worker_bridge.reset_worker_wire_state()
    worker_bridge.reset_global_wire_stats()
    try:
        # 1. Auto mode: falls back cleanly without sending frames, leaking SHM, or popping results.
        cap_auto = _CapQueue(key)
        w_auto = _fake_worker(result_queue=cap_auto, _results={1960: object(), 1961: object()})
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(wc, "write_shm_bytes", _enospc_on_large_write)
            published_auto = worker_bridge.worker_publish_responses(
                w_auto,
                [_make_rsp(1960, good_logits), _make_rsp(1961, bad_logits)],
                mode="auto",
            )
        assert published_auto is False
        assert cap_auto.sent == []
        assert w_auto.popped == []
        assert worker_bridge._WORKER_FRAME_SEQ == {}
        assert worker_bridge._WORKER_ITER_COUNTER == 0
        assert worker_bridge.get_global_wire_stats()["pickle_fallbacks"] == 1
        assert created_paths and all(not p.exists() for p in created_paths)

        # 2a. Strict mode under default 128 MiB inline retry cap: retries the lane inline and
        #     delivers both 1962 and 1963 as ZmqStepResponse with logits intact and zero SHM left.
        created_paths.clear()
        cap_strict_inline = _CapQueue(key)
        aborted_inline: list[int] = []
        w_strict_inline = _fake_worker(
            result_queue=cap_strict_inline,
            _results={1962: object(), 1963: object()},
            abort_request=aborted_inline.append,
        )
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(wc, "write_shm_bytes", _enospc_on_large_write)
            published_strict_inline = worker_bridge.worker_publish_responses(
                w_strict_inline,
                [_make_rsp(1962, good_logits), _make_rsp(1963, bad_logits)],
                mode="strict",
            )
        assert published_strict_inline is True
        assert len(cap_strict_inline.sent) == 1
        assert aborted_inline == []
        decoded_inline = proxy_decode_raw_frame(cap_strict_inline.sent[0], key)
        assert decoded_inline is not None and len(decoded_inline) == 2
        by_cid_inline = {r.client_id: r for r in decoded_inline}
        for cid in (1962, 1963):
            assert isinstance(by_cid_inline[cid], ZmqStepResponse)
            result = require_step_result(by_cid_inline[cid])
            assert result.output_token_ids == [[42]]
            assert result.generation_logits is not None
        assert all(not p.exists() for p in created_paths)

        # 2b. Strict mode with a small inline cap: 1963 exceeds the cap and is isolated as a
        #     generic ErrorResponse (without leaking /dev/shm path), while 1962 succeeds.
        created_paths.clear()
        cap_strict_iso = _CapQueue(key)
        aborted_iso: list[int] = []
        w_strict_iso = _fake_worker(
            result_queue=cap_strict_iso,
            _results={1964: object(), 1965: object()},
            abort_request=aborted_iso.append,
        )
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(wc, "write_shm_bytes", _enospc_on_large_write)
            mp.setattr(worker_bridge, "_STRICT_INLINE_RETRY_MAX_BYTES", 290_000)
            published_strict_iso = worker_bridge.worker_publish_responses(
                w_strict_iso,
                [_make_rsp(1964, good_logits), _make_rsp(1965, bad_logits)],
                mode="strict",
            )
        assert published_strict_iso is True
        assert len(cap_strict_iso.sent) == 1
        decoded_iso = proxy_decode_raw_frame(cap_strict_iso.sent[0], key)
        assert decoded_iso is not None and len(decoded_iso) == 2
        by_cid_iso = {r.client_id: r for r in decoded_iso}
        assert isinstance(by_cid_iso[1964], ZmqStepResponse)
        result = require_step_result(by_cid_iso[1964])
        assert result.output_token_ids == [[42]]
        assert result.generation_logits is not None
        assert isinstance(by_cid_iso[1965], ErrorResponse)
        err_msg_iso = str(by_cid_iso[1965].error_msg)
        assert "/dev/shm" not in err_msg_iso
        assert "No space left on device" not in err_msg_iso
        assert all(not p.exists() for p in created_paths)

        # 2c. Strict mode where each item fits individually under the inline cap (~266 KiB each),
        #     but SHM fails for all writes and the combined lane (~532 KiB) exceeds the cap (~400 KiB):
        #     publisher isolates only enough large items for the remaining healthy sibling to fit
        #     inline, emitting a generic ErrorResponse (without leaking /dev/shm) for the victim.
        created_paths.clear()
        cap_strict_comb = _CapQueue(key)
        w_strict_comb = _fake_worker(
            result_queue=cap_strict_comb,
            _results={1966: object(), 1967: object()},
            abort_request=lambda _cid: None,
        )
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            mp.setattr(wc, "write_shm_bytes", _enospc_always)
            mp.setattr(worker_bridge, "_STRICT_INLINE_RETRY_MAX_BYTES", 400_000)
            published_comb = worker_bridge.worker_publish_responses(
                w_strict_comb,
                [_make_rsp(1966, good_logits), _make_rsp(1967, good_logits)],
                mode="strict",
            )
        assert published_comb is True
        assert len(cap_strict_comb.sent) == 1
        decoded_comb = proxy_decode_raw_frame(cap_strict_comb.sent[0], key)
        assert decoded_comb is not None and len(decoded_comb) == 2
        by_cid_comb = {r.client_id: r for r in decoded_comb}
        assert isinstance(by_cid_comb[1966], ZmqStepResponse)
        result = require_step_result(by_cid_comb[1966])
        assert result.output_token_ids == [[42]]
        assert result.generation_logits is not None
        assert isinstance(by_cid_comb[1967], ErrorResponse)
        assert "/dev/shm" not in str(by_cid_comb[1967].error_msg)
        assert "No space left on device" not in str(by_cid_comb[1967].error_msg)
        assert all(not p.exists() for p in created_paths)
    finally:
        for p in created_paths:
            if p.exists():
                p.unlink()
        worker_bridge.reset_worker_wire_state()
        worker_bridge.reset_global_wire_stats()


def test_streaming_auto_pickle_fallback_advances_emitted_tokens_for_resumed_proto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunk 1 proto -> chunk 2 pickle fallback -> chunk 3 proto keeps completion_tokens & token_range."""
    import threading

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    class _DualQueue:
        def __init__(self, hmac_key: bytes) -> None:
            self.hmac_key = hmac_key
            self.sent: list[bytes] = []
            self.pickled: list[object] = []

        def send_raw(self, raw: bytes) -> None:
            self.sent.append(raw)

        def put(self, batch: object) -> None:
            self.pickled.append(batch)

    key = os.urandom(32)
    q = _DualQueue(key)
    cid = 1970
    cid_sibling = 1971
    gen_res = types.SimpleNamespace(
        _streaming=True,
        sampling_params=_MockSamplingParams(n=1),
        _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 2, 3, 4, 5]),
    )
    worker = _fake_worker(
        result_queue=q,
        postproc_queues=None,
        frontend_result_queues=None,
        enable_postprocess_parallel=False,
        _results_lock=threading.RLock(),
        _results={cid: gen_res, cid_sibling: object()},
    )
    orig_pop = worker._pop_result

    def _pop_and_clear(pop_cid: int) -> None:
        worker._results.pop(pop_cid, None)
        orig_pop(pop_cid)
        worker_bridge.clear_client_wire_state(worker, pop_cid)

    worker._pop_result = _pop_and_clear

    helper = base_worker.AwaitResponseHelper(worker)
    helper.serve_engine_wire_mode = "auto"

    chunk1 = ZmqStepResponse(
        client_id=cid,
        request_id=cid,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[10]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
        ),
    )
    chunk2 = ZmqStepResponse(
        client_id=cid,
        request_id=cid,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[11]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
        ),
    )
    unsupported_sibling = ZmqStepResponse(
        client_id=cid_sibling,
        request_id=cid_sibling,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[99]],
            finish_reasons=[ZmqFinishReason.END_ID],
            generation_logits=types.SimpleNamespace(dtype="torch.complex64"),
        ),
    )
    chunk3_final = ZmqStepResponse(
        client_id=cid,
        request_id=cid,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[12]],
            finish_reasons=[ZmqFinishReason.END_ID],
            generation_logits=_make_f32_tensor((1, 1, 4), [0.1, 0.2, 0.3, 0.4]),
        ),
    )

    worker_bridge.reset_worker_wire_state()
    worker_bridge.reset_global_wire_stats()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)

            # Chunk 1 goes over protobuf.
            helper.handle_for_ipc_batched([chunk1])
            assert len(q.sent) == 1 and q.pickled == []

            # Chunk 2 falls back to pickle due to the unsupported sibling in the same batch.
            helper.handle_for_ipc_batched([chunk2, unsupported_sibling])
            assert len(q.sent) == 1 and len(q.pickled) == 1

            # Chunk 3 resumes protobuf with final generation_logits and no explicit usage.
            helper.handle_for_ipc_batched([chunk3_final])
            assert len(q.sent) == 2

        _, _, payload = unpack_raw_frame(q.sent[1], key)
        smsg = pb.session_pb2.ServerMessage()
        smsg.ParseFromString(payload)
        (row,) = wc.decode_frame(smsg.frame, backend="python")
        assert row.extra is not None
        assert require_row_extra(row).final_info.usage.prompt_tokens == 5
        assert require_row_extra(row).final_info.usage.completion_tokens == 3
        row_extra = require_row_extra(row)
        assert len(row_extra.tensors) == 1
        token_range = row_extra.tensors[0].token_range
        assert (token_range.begin, token_range.end) == (2, 3)

        # Serialized C++ streaming chunk delivered via pickle advances emitted_tokens without
        # mutating _result bytes.
        cid_ser = 1972
        worker._results[cid_ser] = types.SimpleNamespace(
            _streaming=True,
            sampling_params=_MockSamplingParams(n=1),
            _generation_request=types.SimpleNamespace(prompt_token_ids=[1, 2]),
        )

        class _SerChunkResult:
            def __init__(self) -> None:
                self._result: bytes | object = b"serialized-bytes"
                self.is_final = False
                self.is_request_done = False
                self._payload = types.SimpleNamespace(
                    output_token_ids=[[21, 22]],
                    sequence_index=0,
                    context_phase_params=None,
                )

            def get_result(self) -> object:
                return self._payload

        ser_rsp = types.SimpleNamespace(
            client_id=cid_ser,
            request_id=cid_ser,
            result=_SerChunkResult(),
            has_error=lambda: False,
        )
        worker_bridge.record_pickle_published_responses(worker, [ser_rsp])
        assert isinstance(ser_rsp.result._result, bytes)
        wkey = worker_bridge._worker_state_key(worker, create=False)
        st = worker_bridge._CLIENT_STREAM_STATE[(wkey, cid_ser)]
        assert st.emitted_tokens == {0: 2}
    finally:
        worker_bridge.reset_worker_wire_state()
        worker_bridge.reset_global_wire_stats()


def test_auto_mode_late_encode_fallback_preserves_prepared_prompt_logprobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Late auto-mode encode fallback preserves one-shot prompt_logprobs computed in _maybe_wrap_response."""
    import threading

    import torch

    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.utils import ResponseWrapper
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    class _DualQueue:
        def __init__(self, hmac_key: bytes) -> None:
            self.hmac_key = hmac_key
            self.sent: list[bytes] = []
            self.pickled: list[object] = []

        def send_raw(self, raw: bytes) -> None:
            self.sent.append(raw)

        def put(self, batch: object) -> None:
            self.pickled.append(batch)

    class _FakeGenResult:
        def __init__(self) -> None:
            self._streaming = False
            self.sampling_params = _MockSamplingParams(n=1, return_perf_metrics=False)
            self._generation_request = types.SimpleNamespace(prompt_token_ids=[1, 2, 3])
            self._logprob_params: object = types.SimpleNamespace(
                prompt_logprobs=1,
                prompt_logprobs_simple_format=False,
                drop_context_logits=True,
            )

        def clear_logprob_params(self) -> None:
            self._logprob_params = None

    class _PromptLogitsResult:
        def __init__(self) -> None:
            self.is_final = True
            self.is_request_done = True
            self.is_sequence_final = True
            self.output_token_ids = [[4]]
            self.finish_reasons = [ZmqFinishReason.END_ID]
            self.context_logits: Optional[torch.Tensor] = torch.zeros((3, 8), dtype=torch.float32)
            self.context_prompt_logprob_rows = None
            self.context_phase_params = None

        def get_result(self) -> "_PromptLogitsResult":
            return self

    class _PromptLogitsResponse:
        def __init__(self, cid: int) -> None:
            self.client_id = cid
            self.request_id = cid
            self.result = _PromptLogitsResult()

        def has_error(self) -> bool:
            return False

        def clear_context_logits(self) -> None:
            self.result.context_logits = None

    key = os.urandom(32)
    q0 = _DualQueue(key)
    q1 = _DualQueue(key)
    cid0 = (0 << FRONTEND_ID_SHIFT) | 1980
    cid1 = (1 << FRONTEND_ID_SHIFT) | 1981
    gen_res0 = _FakeGenResult()
    gen_res1 = types.SimpleNamespace(
        _streaming=False,
        sampling_params=_MockSamplingParams(n=1, return_perf_metrics=False),
        _logprob_params=None,
        clear_logprob_params=lambda: None,
    )
    worker = _fake_worker(
        result_queue=None,
        postproc_queues=None,
        frontend_result_queues=[q0, q1],
        enable_postprocess_parallel=False,
        _results_lock=threading.RLock(),
        _results={cid0: gen_res0, cid1: gen_res1},
    )
    orig_pop = worker._pop_result

    def _pop_and_remove(pop_cid: int) -> None:
        worker._results.pop(pop_cid, None)
        orig_pop(pop_cid)

    worker._pop_result = _pop_and_remove

    helper = base_worker.AwaitResponseHelper(worker)
    helper.serve_engine_wire_mode = "auto"

    rsp0 = _PromptLogitsResponse(cid0)
    # Lane 1 passes pre-checks and raises ValueError during encode (log_probs length mismatch).
    rsp1 = ZmqStepResponse(
        client_id=cid1,
        request_id=cid1,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[1, 2, 3, 4]],
            log_probs=[[-0.1, -0.2]],
            finish_reasons=[ZmqFinishReason.END_ID],
        ),
    )

    worker_bridge.reset_worker_wire_state()
    worker_bridge.reset_global_wire_stats()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            helper.handle_for_ipc_batched([rsp0, rsp1])

        # One-shot preparation ran during the proto attempt, clearing _logprob_params & context_logits.
        assert gen_res0._logprob_params is None
        assert rsp0.result.context_logits is None
        assert q0.sent == [] and q1.sent == []
        assert worker_bridge.get_global_wire_stats()["pickle_fallbacks"] == 1

        # Pickle fallback must deliver the already-prepared ResponseWrapper with prompt_logprobs intact.
        assert len(q0.pickled) == 1
        lane0_batch = q0.pickled[0]
        assert isinstance(lane0_batch, list) and len(lane0_batch) == 1
        delivered0 = lane0_batch[0]
        assert isinstance(delivered0, ResponseWrapper)
        assert delivered0.logprobs is not None
        assert delivered0.logprobs.prompt is not None
        assert len(delivered0.logprobs.prompt) == 3

        assert len(q1.pickled) == 1
        lane1_batch = q1.pickled[0]
        assert isinstance(lane1_batch, list) and len(lane1_batch) == 1
        assert lane1_batch[0].client_id == cid1
        assert cid0 in worker.popped and cid1 in worker.popped
    finally:
        worker_bridge.reset_worker_wire_state()
        worker_bridge.reset_global_wire_stats()


def test_guided_decoding_json_schema_preserves_dict_and_pydantic_key_order() -> None:
    """Guided decoding dict and Pydantic BaseModel preserve insertion key order (no sort_keys)."""
    import json

    from pydantic import BaseModel

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams

    dict_schema = {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "answer": {"type": "string"},
        },
        "required": ["reasoning", "answer"],
    }
    req_dict = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(
            max_tokens=8, guided_decoding=GuidedDecodingParams(json=dict_schema)
        ),
    ).set_id(2001)
    rebuilt_dict = _send_real_request(req_dict, mode="strict")
    assert rebuilt_dict is not None
    assert rebuilt_dict.sampling_params.guided_decoding is not None
    assert rebuilt_dict.sampling_params.guided_decoding.json == json.dumps(dict_schema)

    class _ReasoningAnswer(BaseModel):
        reasoning: str
        answer: str

    req_model = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(
            max_tokens=8, guided_decoding=GuidedDecodingParams(json=_ReasoningAnswer)
        ),
    ).set_id(2002)
    rebuilt_model = _send_real_request(req_model, mode="strict")
    assert rebuilt_model is not None
    assert rebuilt_model.sampling_params.guided_decoding is not None
    assert rebuilt_model.sampling_params.guided_decoding.json == json.dumps(
        _ReasoningAnswer.model_json_schema()
    )
    assert rebuilt_model.sampling_params.guided_decoding.json.index(
        '"reasoning"'
    ) < rebuilt_model.sampling_params.guided_decoding.json.index('"answer"')


def test_empty_message_error_response_encodes_and_decodes_as_error_row() -> None:
    """ErrorResponse(cid, '', rid) encodes as FINISH_REASON_ERROR and decodes as an error row."""
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    err = ErrorResponse(2010, "", 2010)
    smsg = encode_step_responses([err], frame_seq=1)
    (row,) = wc.decode_frame(smsg.frame)
    assert row.finish == pb.common_pb2.FINISH_REASON_ERROR
    assert row.extra is not None and require_row_extra(row).HasField("error")
    assert require_row_extra(row).error.message == ""

    (dec_step,) = decode_step_frame(smsg, prefer_torch=False)
    assert dec_step.has_error() is True
    assert dec_step.client_id == 2010

    key = os.urandom(32)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg.SerializeToString(), key)
    (dec_proxy,) = proxy_decode_raw_frame(raw, key)
    assert isinstance(dec_proxy, ErrorResponse)
    assert dec_proxy.client_id == 2010


def test_a_rejection_keeps_its_type_through_the_proxy_decoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A RequestRejectedError crosses protobuf IPC as INVALID_ARGUMENT and is rebuilt.

    Its frame also carries another request's error, a third request's output,
    and a row of the rejected request that fails to decode locally, which keep
    their kinds.
    """
    from tensorrt_llm.executor.utils import ErrorResponse, RequestError, RequestRejectedError
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    done = ZmqStepResponse(
        client_id=2013,
        request_id=2013,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[5]],
            finish_reasons=[ZmqFinishReason.LENGTH],
        ),
    )
    smsg = encode_step_responses(
        [
            ErrorResponse(2011, RequestRejectedError("bad prompt"), 2011),
            # Another request's internal error, with the same message.
            ErrorResponse(2012, RequestError("bad prompt"), 2012),
            done,
            dataclasses.replace(done, client_id=2011, request_id=2011),
        ],
        frame_seq=1,
    )
    rows = wc.decode_frame(smsg.frame)
    assert [require_row_extra(row).error.code for row in rows[:2]] == [
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        pb.common_pb2.ERROR_CODE_INTERNAL,
    ]

    key = os.urandom(32)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg.SerializeToString(), key)

    def _fail(*args: object) -> None:
        raise ValueError("unreadable")

    # 2011's output row fails to decode on the proxy.
    monkeypatch.setattr(proxy_wire, "_apply_empty_additional_outputs", _fail)
    unreadable = types.SimpleNamespace(sampling_params=types.SimpleNamespace())
    rejected, failed, output, undecoded = proxy_decode_raw_frame(
        raw, key, results_map={2011: unreadable}
    )
    assert isinstance(rejected, ErrorResponse) and isinstance(failed, ErrorResponse)
    assert (rejected.client_id, rejected.request_id) == (2011, 2011)
    assert type(rejected.error_msg) is RequestRejectedError
    assert str(rejected.error_msg) == "bad prompt"
    assert (failed.client_id, failed.request_id) == (2012, 2012)
    assert failed.error_msg == "bad prompt"
    assert not isinstance(output, ErrorResponse)
    assert output.client_id == 2013 and not output.has_error()
    assert undecoded == ErrorResponse(2011, "Failed to decode response payload", 2011)


def test_error_row_from_an_independent_protobuf_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.protobuf import descriptor_pool, message_factory

    from tensorrt_llm.executor.utils import ErrorResponse

    # The Python decoder receives the peer's message objects directly.
    monkeypatch.setattr(wc._native, "native_module", lambda: None)
    frame = encode_step_responses([ErrorResponse(17, "request failed", 17)], frame_seq=1).frame
    descriptor = frame.DESCRIPTOR
    pool = descriptor_pool.DescriptorPool()
    for file in (*descriptor.file.dependencies, descriptor.file):
        pool.AddSerializedFile(file.serialized_pb)
    frame_type = message_factory.GetMessageClass(pool.FindMessageTypeByName(descriptor.full_name))
    peer_frame = frame_type.FromString(frame.SerializeToString())

    (response,) = decode_step_frame(peer_frame, prefer_torch=False)

    assert response.client_id == 17
    assert response.error_msg == "request failed"


def test_legacy_multimodal_model_inputs_reject_tuple_and_numpy_and_preserve_mixed_list_types() -> (
    None
):
    """Legacy inputs reject unsupported types and retain mixed-list element types."""
    import numpy as np

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
    )
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    rejected_values: list[tuple[str, object]] = [
        ("tuple", (1, 2)),
        ("np_float64", np.float64(1.25)),
        ("np_str", np.str_("abc")),
        ("np_ndarray", np.array([1, 2], dtype=np.int32)),
        ("list_with_tuple", [1, (2, 3)]),
        ("list_with_np_scalar", [1, np.float64(2.5)]),
    ]
    reset_global_wire_stats()
    try:
        for idx, (label, bad_val) in enumerate(rejected_values, start=2020):
            req = GenerationRequest(
                [1, 2, 3],
                sampling_params=SamplingParams(max_tokens=4),
                multimodal_params=MultimodalParams(multimodal_data={"image": {label: bad_val}}),
            ).set_id(idx)
            with pytest.raises(TypeError):
                encode_generation_requests([req], strict=True, legacy_multimodal=True)

            cap_auto = _CapQueue(key)
            assert proxy_send_request(cap_auto, req, mode="auto", peer_protocol_minor=2) is False
            assert cap_auto.sent == []

            cap_strict = _CapQueue(key)
            with pytest.raises(StrictProtoWireError):
                proxy_send_request(cap_strict, req, mode="strict", peer_protocol_minor=2)
            assert cap_strict.sent == []

        assert get_global_wire_stats()["pickle_fallbacks"] == len(rejected_values)

        # Mixed int/float list encodes per-element and preserves exact Python int vs float types.
        req_mixed = GenerationRequest(
            [1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
            multimodal_params=MultimodalParams(multimodal_data={"image": {"mixed": [1, 2.5]}}),
        ).set_id(2030)
        rebuilt = _send_real_request(req_mixed, mode="strict")
        assert rebuilt is not None
        assert rebuilt.multimodal_params is not None
        mixed_out = rebuilt.multimodal_params.multimodal_data["image"]["mixed"]
        assert isinstance(mixed_out, list) and len(mixed_out) == 2
        assert type(mixed_out[0]) is int and mixed_out[0] == 1
        assert type(mixed_out[1]) is float and mixed_out[1] == pytest.approx(2.5)
    finally:
        reset_global_wire_stats()


def test_kv_retention_duration_exact_integer_ms_and_uint32_bounds() -> None:
    """KV retention timedelta uses exact floor-division ms and rejects negative or > uint32_max."""
    import datetime

    # Exact integer milliseconds (1001 ms must not truncate to 1000 via float * 1000).
    ret_ok = types.SimpleNamespace(
        token_range_retention_configs=[
            types.SimpleNamespace(
                token_start=0,
                token_end=16,
                priority=80,
                duration_ms=datetime.timedelta(milliseconds=1001),
            )
        ],
        decode_retention_priority=50,
        decode_duration_ms=datetime.timedelta(milliseconds=1001),
        transfer_mode=1,
        directory="",
    )
    req_ok = _MockGenerationRequest(
        prompt_token_ids=[1, 2, 3],
        sampling_params=_MockSamplingParams(max_tokens=4),
        id=2040,
        kv_cache_retention_config=ret_ok,
    )
    cmsg_ok = encode_generation_requests([req_ok], strict=True)
    pb_ret = cmsg_ok.submit_batch.requests[0].kv.retention
    assert pb_ret.ranges[0].duration_ms == 1001
    assert pb_ret.decode_duration_ms == 1001

    # Negative and > uint32_max durations raise OverflowError.
    for bad_dur in (
        datetime.timedelta(milliseconds=-1),
        datetime.timedelta(milliseconds=0x100000000),
    ):
        ret_bad_range = types.SimpleNamespace(
            token_range_retention_configs=[
                types.SimpleNamespace(
                    token_start=0,
                    token_end=8,
                    priority=50,
                    duration_ms=bad_dur,
                )
            ],
            decode_retention_priority=35,
            decode_duration_ms=None,
            transfer_mode=0,
            directory="",
        )
        req_bad_range = _MockGenerationRequest(
            prompt_token_ids=[1, 2, 3],
            sampling_params=_MockSamplingParams(max_tokens=4),
            id=2041,
            kv_cache_retention_config=ret_bad_range,
        )
        with pytest.raises(OverflowError):
            encode_generation_requests([req_bad_range], strict=True)

        ret_bad_decode = types.SimpleNamespace(
            token_range_retention_configs=[],
            decode_retention_priority=35,
            decode_duration_ms=bad_dur,
            transfer_mode=0,
            directory="",
        )
        req_bad_decode = _MockGenerationRequest(
            prompt_token_ids=[1, 2, 3],
            sampling_params=_MockSamplingParams(max_tokens=4),
            id=2042,
            kv_cache_retention_config=ret_bad_decode,
        )
        with pytest.raises(OverflowError):
            encode_generation_requests([req_bad_decode], strict=True)


def test_proxy_send_and_worker_reconstruct_do_not_synthesize_arrival_time() -> None:
    """arrival_time=None stays unset on request and rebuilt worker request when return_perf_metrics=True."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    q = _CapQueue(key)
    req = GenerationRequest(
        [1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4, return_perf_metrics=True),
        arrival_time=None,
    ).set_id(2050)
    assert req.arrival_time is None
    assert proxy_send_request(q, req, mode="strict") is True
    assert req.arrival_time is None

    worker_stub = types.SimpleNamespace(
        llm_args=types.SimpleNamespace(return_perf_metrics=True),
    )
    (rebuilt,) = worker_decode_raw_frame(q.sent[0], key, worker=worker_stub, strict=True)
    assert isinstance(rebuilt, GenerationRequest)
    assert rebuilt.arrival_time is None


def test_proxy_decode_preserves_empty_additional_outputs_dicts() -> None:
    """proxy_decode_raw_frame returns {} for additional_*_outputs when requested and no tensors arrived."""
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    step_rsp = ZmqStepResponse(
        client_id=2060,
        request_id=2060,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[42]],
            finish_reasons=[ZmqFinishReason.END_ID],
            additional_context_outputs=None,
            additional_generation_outputs=None,
        ),
    )
    smsg = encode_step_responses([step_rsp], frame_seq=1)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg.SerializeToString(), key)
    sp = SamplingParams(max_tokens=4, additional_model_outputs=["hidden_states"])
    results_map = {2060: types.SimpleNamespace(sampling_params=sp)}
    (decoded,) = proxy_decode_raw_frame(raw, key, results_map=results_map)
    result = require_step_result(decoded)
    assert result.additional_context_outputs == {}
    assert result.additional_generation_outputs == {}

    # When a prior streaming chunk already delivered additional_context_outputs on
    # GenerationResult._outputs[0], subsequent chunks must keep additional_context_outputs=None
    # so GenerationResult._handle_sequence does not clobber the earlier context tensors with {}.
    prior_out = types.SimpleNamespace(
        additional_context_outputs={"hidden_states": [1.0]},
        additional_generation_outputs=None,
    )
    results_map_stream = {
        2060: types.SimpleNamespace(sampling_params=sp, _outputs=[prior_out]),
    }
    (decoded_stream,) = proxy_decode_raw_frame(raw, key, results_map=results_map_stream)
    result = require_step_result(decoded_stream)
    assert result.additional_context_outputs is None
    assert result.additional_generation_outputs == {}


def test_trimmed_prompt_tail_request_in_worker_publish_and_strict_peer_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Track full length after pickle trimming and validate the strict peer version."""
    from tensorrt_llm.executor import base_worker
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client.proxy import (
        GenerationExecutorFrontendProxy,
        _validate_serve_engine_prompt_tail,
    )
    from tensorrt_llm.sampling_params import SamplingParams

    # Build a GenerationRequest that went through pickle prompt-tail trimming so accessing
    # .prompt_token_ids raises RuntimeError while .prompt_len returns the full prompt length.
    orig_req = GenerationRequest(
        [10, 11, 12, 13, 14, 15],
        sampling_params=SamplingParams(max_tokens=4),
        streaming=True,
    ).set_id(2070)
    orig_req._prompt_tail_tokens = 2
    trimmed_req: GenerationRequest = pickle.loads(pickle.dumps(orig_req))
    assert trimmed_req._prompt_trimmed_prefix == 4
    assert trimmed_req.prompt_len == 6
    with pytest.raises(RuntimeError, match="gen_prompt_tail_tokens"):
        _ = trimmed_req.prompt_token_ids

    key = os.urandom(32)
    cap_q = _CapQueue(key)
    gen_res = types.SimpleNamespace(
        _streaming=True,
        sampling_params=trimmed_req.sampling_params,
        _generation_request=trimmed_req,
    )
    worker = _fake_worker(result_queue=cap_q, _results={2070: gen_res})

    worker_bridge.reset_worker_wire_state()
    worker_bridge.reset_global_wire_stats()
    try:
        # 1. record_pickle_published_responses reads prompt_len without crashing on .prompt_token_ids.
        chunk1 = ZmqStepResponse(
            client_id=2070,
            request_id=2070,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                output_token_ids=[[100]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            ),
        )
        worker_bridge.record_pickle_published_responses(worker, [chunk1])
        wk = worker_bridge._worker_state_key(worker, create=False)
        assert wk is not None
        st = worker_bridge._CLIENT_STREAM_STATE[(wk, 2070)]
        assert st.prompt_len == 6
        assert st.emitted_tokens[0] == 1

        # 2. worker_publish_responses (auto) also works on a fresh worker with a trimmed request.
        worker2 = _fake_worker(result_queue=cap_q, _results={2071: gen_res})
        chunk_final = ZmqStepResponse(
            client_id=2071,
            request_id=2071,
            result=ZmqStepResult(
                is_final=True,
                is_request_done=True,
                output_token_ids=[[101]],
                finish_reasons=[ZmqFinishReason.END_ID],
            ),
        )
        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "_PUBLISH_HELPERS", None)
            mp.setattr(base_worker, "_maybe_wrap_response", lambda _w, r: r)
            assert worker_bridge.worker_publish_responses(worker2, [chunk_final], mode="auto")
        assert len(cap_q.sent) == 1
        _, _, payload = unpack_raw_frame(cap_q.sent[0], key)
        smsg = pb.session_pb2.ServerMessage.FromString(payload)
        (dec_rsp,) = decode_step_frame(smsg, prefer_torch=False)
        assert dec_rsp.result is not None
        assert dec_rsp.result.usage is not None
        assert dec_rsp.result.usage["prompt_tokens"] == 6

        # 3. A strict frontend requires v1.2 to send trimmed prompts.
        _validate_serve_engine_prompt_tail(64, "auto", 1)
        _validate_serve_engine_prompt_tail(0, "strict", 1)
        _validate_serve_engine_prompt_tail(None, "strict", 1)
        _validate_serve_engine_prompt_tail(64, "strict", 2)
        with pytest.raises(ValueError, match="gen_prompt_tail_tokens"):
            _validate_serve_engine_prompt_tail(64, "strict", 1)

        with monkeypatch.context() as mp:
            mp.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
            with pytest.raises(ValueError, match="gen_prompt_tail_tokens"):
                GenerationExecutorFrontendProxy(
                    {
                        "result_addrs": ["inproc://lane0", "inproc://lane1"],
                        "prompt_tail_tokens": 64,
                    },
                    frontend_id=1,
                )
    finally:
        worker_bridge.reset_worker_wire_state()
        worker_bridge.reset_global_wire_stats()


def test_proxy_send_request_oserror_auto_warn_once_and_strict_generic_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """proxy_send_request catches OSError: auto falls back & warns once; strict raises generic error."""
    import errno

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    big_tensor = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 80000),
        data=b"\x00" * (80000 * 4),
    )

    def _make_mm_req(cid: int) -> GenerationRequest:
        return GenerationRequest(
            [1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
            multimodal_params=MultimodalParams(
                multimodal_data={"image": {"pixel_values": big_tensor}}
            ),
        ).set_id(cid)

    def _enospc_write(
        data: bytes | bytearray | memoryview, *, prefix: str = "trtllm_se_"
    ) -> object:
        del data, prefix
        raise OSError(errno.ENOSPC, "No space left on device: /dev/shm/trtllm_se_leak")

    warnings_seen: list[tuple[object, ...]] = []
    proxy_wire.reset_proxy_wire_state()
    worker_bridge.reset_global_wire_stats()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(wc, "write_shm_bytes", _enospc_write)
            mp.setattr(
                proxy_wire.logger,
                "warning",
                lambda *args, **_kwargs: warnings_seen.append(args),
            )
            cap_auto = _CapQueue(key)
            assert proxy_wire.proxy_send_request(cap_auto, _make_mm_req(2080), mode="auto") is False
            assert proxy_wire.proxy_send_request(cap_auto, _make_mm_req(2081), mode="auto") is False
            assert cap_auto.sent == []
            assert len(warnings_seen) == 1
            assert worker_bridge.get_global_wire_stats()["pickle_fallbacks"] == 2

            cap_strict = _CapQueue(key)
            with pytest.raises(StrictProtoWireError) as exc_info:
                proxy_wire.proxy_send_request(cap_strict, _make_mm_req(2082), mode="strict")
            err_text = str(exc_info.value)
            assert "/dev/shm" not in err_text
            assert "No space left on device" not in err_text
            assert cap_strict.sent == []
    finally:
        proxy_wire.reset_proxy_wire_state()
        worker_bridge.reset_global_wire_stats()


def test_missing_response_shm_isolates_single_row_and_proxy_shutdown_sweeps_response_token() -> (
    None
):
    """Missing SHM on row 0 isolates only row 0 with generic error; proxy shutdown sweeps response token."""
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.executor.zmq_wire.codec import shm_locations_in, unlink_untracked_shm
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    key = os.urandom(32)
    big_a = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 70000),
        data=b"\x01" * (70000 * 4),
    )
    big_b = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 70000),
        data=b"\x02" * (70000 * 4),
    )
    rsp0 = ZmqStepResponse(
        client_id=2090,
        request_id=2090,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[11]],
            finish_reasons=[ZmqFinishReason.END_ID],
            generation_logits=big_a,
        ),
    )
    rsp1 = ZmqStepResponse(
        client_id=2091,
        request_id=2091,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[22]],
            finish_reasons=[ZmqFinishReason.END_ID],
            generation_logits=big_b,
        ),
    )

    smsg = encode_step_responses([rsp0, rsp1], frame_seq=1)
    rows = wc.decode_frame(smsg.frame)
    assert len(rows) == 2
    row0_shms = shm_locations_in(rows[0].extra)
    row1_shms = shm_locations_in(rows[1].extra)
    assert len(row0_shms) == 1 and len(row1_shms) == 1
    try:
        # Remove row 0's SHM segment before proxy decode; row 1 must still decode cleanly.
        wc.unlink_shm(row0_shms[0])
        raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg.SerializeToString(), key)
        failed_handles: list[tuple[int, Exception]] = []
        decoded = proxy_decode_raw_frame(raw, key, failed_handles_out=failed_handles)
        assert decoded is not None and len(decoded) == 2
        assert isinstance(decoded[0], ErrorResponse)
        assert decoded[0].client_id == 2090
        assert "/dev/shm" not in str(decoded[0].error_msg)
        assert row0_shms[0].name not in str(decoded[0].error_msg)
        assert len(failed_handles) == 1 and failed_handles[0][0] == 2090

        assert isinstance(decoded[1], ZmqStepResponse)
        assert decoded[1].client_id == 2091
        result = require_step_result(decoded[1])
        assert result.output_token_ids == [[22]]
        assert result.generation_logits is not None
        assert not wc._shm_path_for_name(row1_shms[0].name).exists()
    finally:
        unlink_untracked_shm(row0_shms + row1_shms)

    # 2. Per-engine response SHM token sweep on proxy shutdown removes queued response SHM files.
    import concurrent.futures

    token = worker_bridge.init_worker_response_shm_token()
    queued_path = None
    try:
        with wc.use_shm_token(token):
            loc = wc.write_shm_bytes(b"queued-response-payload")
        assert loc.name.startswith(f"/trtllm_se_{token}_")
        queued_path = wc._shm_path_for_name(loc.name)
        assert queued_path.exists()

        done_fut: concurrent.futures.Future[None] = concurrent.futures.Future()
        done_fut.set_result(None)

        class _Closable:
            def close(self) -> None:
                pass

            def shutdown(self) -> None:
                pass

            def abandon(self) -> None:
                pass

        proxy = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
        proxy.workers_started = True
        proxy.doing_shutdown = True
        proxy._engine_dead = False
        proxy._fatal_error = None
        proxy._serve_engine_wire_mode = "strict"
        proxy._frontend_id = 0
        proxy._num_frontends = 1
        proxy._wire_session_key = None
        proxy._worker_response_shm_token = token
        proxy._rank0_process_dead = False
        proxy._multi_frontend_ipc_dir = None
        proxy._results = {}
        proxy.mpi_futures = [done_fut]
        proxy.dispatch_result_thread = None
        proxy.rpc_client = None
        proxy.request_queue = _Closable()
        proxy.worker_init_status_queue = _Closable()
        proxy.result_queue = _Closable()
        proxy._resource_governor_queue = None
        proxy.profile_ack_queue = None
        proxy._owns_mpi_session = True
        proxy.mpi_session = _Closable()
        proxy._request_sender = None
        proxy._shutdown_sentinel_error = None
        proxy._handle_background_error = lambda: None

        proxy.shutdown()
        assert not queued_path.exists()
        assert proxy._worker_response_shm_token is None
    finally:
        if queued_path is not None:
            queued_path.unlink(missing_ok=True)
        worker_bridge.reset_worker_wire_state()


def test_decode_and_reconstruct_or_error_sanitizes_oserror_shm_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_decode_and_reconstruct_or_error returns a generic error message without leaking /dev/shm."""
    import errno

    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire import worker_bridge

    req_proto = pb.request_pb2.Request(handle=2100, prompt_tokens=[1, 2, 3])

    def _raise_shm_enoent(*_args: object, **_kwargs: object) -> object:
        raise FileNotFoundError(
            errno.ENOENT,
            "No such file or directory",
            "/dev/shm/trtllm_se_sensitive_segment",
        )

    monkeypatch.setattr(worker_bridge, "decode_request_proto", _raise_shm_enoent)
    err = worker_bridge._decode_and_reconstruct_or_error(req_proto, worker=None)
    assert isinstance(err, ErrorResponse)
    assert err.client_id == 2100
    assert "/dev/shm" not in str(err.error_msg)
    assert "trtllm_se_sensitive_segment" not in str(err.error_msg)
    assert "shared memory or I/O error" in str(err.error_msg)


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("masked", [False, True], ids=["dense", "masked"])
def test_prompt_embeds_roundtrip_dtypes_masks_and_prebuilt(dtype_name: str, masked: bool) -> None:
    """PromptEmbeds with rows round-trips across all supported dtypes, masks, and Prebuilt subclass."""
    import torch

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.inputs.prompt_embeds import (
        PrebuiltPromptEmbeds,
        PromptEmbeds,
        build_prompt_embeds,
        prebuild_prompt_embeds,
    )
    from tensorrt_llm.sampling_params import SamplingParams

    dtype = getattr(torch, dtype_name)
    if masked:
        rows = torch.tensor([[0.5, -1.25, 2.0, 0.25], [1.0, 0.5, -0.5, 3.0]], dtype=dtype)
        token_ids, embeds = build_prompt_embeds(
            [11, 0, 22, 0, 33], rows, [False, True, False, True, False]
        )
    else:
        rows = torch.tensor(
            [[0.5, -1.25, 2.0, 0.25], [1.0, 0.5, -0.5, 3.0], [-0.25, 0.75, 1.5, -2.0]], dtype=dtype
        )
        token_ids, embeds = build_prompt_embeds(None, rows)

    req = GenerationRequest(token_ids, SamplingParams(max_tokens=4), prompt_embeds=embeds).set_id(
        701
    )
    rebuilt = _send_real_request(req, mode="strict")
    assert rebuilt is not None
    assert type(rebuilt.prompt_embeds) is PromptEmbeds
    assert rebuilt.prompt_embeds.prefillable is True
    assert rebuilt.prompt_embeds.dtype == embeds.dtype
    assert rebuilt.prompt_embeds.hidden_size == embeds.hidden_size
    assert rebuilt.prompt_embeds.digest == embeds.digest
    assert rebuilt.prompt_embeds.row_digests == embeds.row_digests
    assert torch.equal(rebuilt.prompt_embeds.positions, embeds.positions)
    assert rebuilt.prompt_embeds.embeds is not None
    assert torch.equal(rebuilt.prompt_embeds.embeds, embeds.embeds)

    # PrebuiltPromptEmbeds (frontend ownership subclass) is accepted and decoded as plain PromptEmbeds.
    prebuilt_ids, prebuilt = prebuild_prompt_embeds(None, rows)
    assert isinstance(prebuilt, PrebuiltPromptEmbeds)
    req_pre = GenerationRequest(
        prebuilt_ids, SamplingParams(max_tokens=4), prompt_embeds=prebuilt
    ).set_id(702)
    rebuilt_pre = _send_real_request(req_pre, mode="strict")
    assert rebuilt_pre is not None
    assert type(rebuilt_pre.prompt_embeds) is PromptEmbeds
    assert rebuilt_pre.prompt_embeds.digest == prebuilt.digest
    assert torch.equal(rebuilt_pre.prompt_embeds.embeds, prebuilt.embeds)


def test_prompt_embeds_transport_shm_blob_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PromptEmbeds tensors follow inline, SHM, blob-store, and encode/decode SHM cleanup paths."""
    import pathlib

    import torch

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.executor.zmq_wire.codec import (
        decode_submit_batch,
        encode_generation_requests,
        shm_locations_in,
    )
    from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds
    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        proxy_send_request,
        reset_proxy_wire_state,
    )
    from tensorrt_llm.sampling_params import SamplingParams

    rows = torch.linspace(-1.0, 1.0, 64, dtype=torch.float32).reshape(4, 16)
    token_ids, embeds = build_prompt_embeds(None, rows)
    req = GenerationRequest(token_ids, SamplingParams(max_tokens=4), prompt_embeds=embeds).set_id(
        710
    )

    # 1. Forced SHM delivery: encodes as SHM, decodes and unlinks cleanly.
    created_shm: list[pathlib.Path] = []
    created_locs: list[pb.common_pb2.ShmLocation] = []
    orig_write = wc.write_shm_bytes

    def _recording_write(data: bytes) -> pb.common_pb2.ShmLocation:
        loc = orig_write(data)
        created_locs.append(loc)
        created_shm.append(wc._shm_path_for_name(loc.name))
        return loc

    monkeypatch.setattr(wc, "write_shm_bytes", _recording_write)
    try:
        cmsg = encode_generation_requests([req], max_inline_bytes=0)
        assert cmsg.submit_batch.requests[0].prompt_embeds.embeds.WhichOneof("location") == "shm"
        assert len(created_shm) == 1 and created_shm[0].exists()
        (dreq,) = decode_submit_batch(cmsg.submit_batch, unlink_shm=True)
        assert not created_shm[0].exists()
        assert dreq.prompt_embeds is not None
        assert torch.equal(dreq.prompt_embeds.embeds, embeds.embeds)
    finally:
        for loc in created_locs:
            wc.unlink_shm(loc)

    # 2. Blob-store delivery round-trip.
    blob_store = LocalBlobStore()
    cmsg_blob = encode_generation_requests(
        [req],
        delivery_pref=(pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,),
        max_inline_bytes=0,
        blob_store=blob_store,
        session_id=17,
    )
    assert cmsg_blob.submit_batch.requests[0].prompt_embeds.embeds.WhichOneof("location") == "blob"
    (dreq_blob,) = decode_submit_batch(cmsg_blob.submit_batch, blob_store=blob_store, session_id=17)
    assert dreq_blob.prompt_embeds is not None
    assert torch.equal(dreq_blob.prompt_embeds.embeds, embeds.embeds)

    # 3. Batch mid-failure rolls back SHM written for an earlier prompt_embeds request.
    created_shm.clear()
    created_locs.clear()
    bad_req = GenerationRequest(
        [1, 2],
        SamplingParams(max_tokens=4),
        prompt_adapter_request=types.SimpleNamespace(id=1),
    ).set_id(711)
    try:
        with pytest.raises(Exception):
            encode_generation_requests([req, bad_req], max_inline_bytes=0)
        assert len(created_shm) == 1 and not created_shm[0].exists()
    finally:
        for loc in created_locs:
            wc.unlink_shm(loc)

    # 4. Send exception in proxy_send_request rolls back SHM written for prompt_embeds.
    created_shm.clear()
    created_locs.clear()
    reset_proxy_wire_state()

    class _FailingQueue:
        hmac_key = os.urandom(32)

        def send_raw(self, _raw: bytes) -> None:
            raise RuntimeError("send boom")

    big_ids, big_embeds = build_prompt_embeds(None, torch.ones((65, 1024), dtype=torch.float32))
    big_req = GenerationRequest(
        big_ids, SamplingParams(max_tokens=4), prompt_embeds=big_embeds
    ).set_id(712)
    try:
        with pytest.raises(RuntimeError, match="send boom"):
            proxy_send_request(_FailingQueue(), big_req, mode="strict")
        assert len(created_shm) == 1 and not created_shm[0].exists()
    finally:
        for loc in created_locs:
            wc.unlink_shm(loc)

    # 5. Receiver-side early metadata validation failure still unlinks unread SHM.
    created_shm.clear()
    created_locs.clear()
    try:
        cmsg_bad = encode_generation_requests([req], max_inline_bytes=0)
        req_proto = cmsg_bad.submit_batch.requests[0]
        assert len(shm_locations_in(req_proto)) == 1
        assert len(created_shm) == 1 and created_shm[0].exists()
        # Corrupt hidden_size so metadata check fails before decode_tensor_ref() is ever called.
        req_proto.prompt_embeds.identity.hidden_size = 999
        err = worker_bridge._decode_and_reconstruct_or_error(req_proto, worker=None)
        assert isinstance(err, ErrorResponse)
        assert not created_shm[0].exists()
    finally:
        for loc in created_locs:
            wc.unlink_shm(loc)


def test_prompt_embeds_validation_and_malformed_rejections() -> None:
    """Rejects illegal prefillable states, non-finite rows, bad metadata/digests, device storage, and prompt-tail."""
    import torch

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.codec import (
        decode_request_proto,
        encode_generation_requests,
    )
    from tensorrt_llm.inputs.prompt_embeds import PromptEmbeds, build_prompt_embeds
    from tensorrt_llm.sampling_params import SamplingParams

    rows = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=torch.float32)
    token_ids, embeds = build_prompt_embeds(None, rows)

    # Identity-only is rejected on aggregated requests.
    req_id_only = GenerationRequest(
        token_ids, SamplingParams(max_tokens=4), prompt_embeds=embeds.identity_only()
    ).set_id(720)
    with pytest.raises(ValueError, match="identity-only"):
        encode_generation_requests([req_id_only])

    # Illegal prefillable combinations are rejected.
    bad_prefill_none = PromptEmbeds(
        embeds=None,
        positions=embeds.positions,
        hidden_size=embeds.hidden_size,
        dtype=embeds.dtype,
        row_digests=embeds.row_digests,
        digest=embeds.digest,
        prefillable=True,
    )
    with pytest.raises(ValueError, match="prefillable"):
        encode_generation_requests(
            [
                GenerationRequest(
                    token_ids, SamplingParams(max_tokens=4), prompt_embeds=bad_prefill_none
                ).set_id(721)
            ]
        )
    bad_rows_non_prefill = PromptEmbeds(
        embeds=embeds.embeds,
        positions=embeds.positions,
        hidden_size=embeds.hidden_size,
        dtype=embeds.dtype,
        row_digests=embeds.row_digests,
        digest=embeds.digest,
        prefillable=False,
    )
    with pytest.raises(ValueError, match="prefillable"):
        encode_generation_requests(
            [
                GenerationRequest(
                    token_ids, SamplingParams(max_tokens=4), prompt_embeds=bad_rows_non_prefill
                ).set_id(722)
            ]
        )

    # Non-finite rows are rejected.
    nan_rows = rows.clone()
    nan_rows[0, 1] = float("nan")
    bad_nan = PromptEmbeds(
        embeds=nan_rows,
        positions=embeds.positions,
        hidden_size=embeds.hidden_size,
        dtype=embeds.dtype,
        row_digests=embeds.row_digests,
        digest=embeds.digest,
        prefillable=True,
    )
    with pytest.raises(ValueError, match="finite"):
        encode_generation_requests(
            [
                GenerationRequest(
                    token_ids, SamplingParams(max_tokens=4), prompt_embeds=bad_nan
                ).set_id(723)
            ]
        )

    # Prompt-tail omission with prompt_embeds is rejected on both encode and decode.
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    req_tail = GenerationRequest(
        token_ids,
        SamplingParams(max_tokens=4),
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only",
            first_gen_tokens=[1],
            ctx_request_id=724,
            opaque_state=b"op-724",
            prompt_embeds=embeds.identity_only(),
        ),
        prompt_embeds=embeds.identity_only(),
    ).set_id(724)
    req_tail._prompt_tail_tokens = 1
    with pytest.raises(ValueError, match="Prompt-tail"):
        encode_generation_requests([req_tail])

    # Wire-level mutations rejected on decode.
    base_cmsg = encode_generation_requests(
        [
            GenerationRequest(token_ids, SamplingParams(max_tokens=4), prompt_embeds=embeds).set_id(
                725
            )
        ]
    )
    base_proto = base_cmsg.submit_batch.requests[0]

    def _clone() -> pb.request_pb2.Request:
        p = pb.request_pb2.Request()
        p.CopyFrom(base_proto)
        return p

    # Tampered row_digests
    p = _clone()
    p.prompt_embeds.identity.row_digests = (
        bytes([p.prompt_embeds.identity.row_digests[0] ^ 1])
        + p.prompt_embeds.identity.row_digests[1:]
    )
    with pytest.raises(ValueError, match="digest"):
        decode_request_proto(p)

    # Tampered digest
    p = _clone()
    p.prompt_embeds.identity.digest = (
        bytes([p.prompt_embeds.identity.digest[0] ^ 1]) + p.prompt_embeds.identity.digest[1:]
    )
    with pytest.raises(ValueError, match="digest"):
        decode_request_proto(p)

    # Duplicate / unsorted / out-of-bounds positions
    p = _clone()
    p.prompt_embeds.identity.positions[:] = [1, 1]
    with pytest.raises(ValueError, match="strictly increasing"):
        decode_request_proto(p)

    p = _clone()
    p.prompt_embeds.identity.positions[:] = [0, 99]
    with pytest.raises(ValueError, match="out of bounds"):
        decode_request_proto(p)

    # Dtype mismatch between identity and TensorRef
    p = _clone()
    p.prompt_embeds.embeds.dtype = pb.common_pb2.DTYPE_F16
    with pytest.raises(ValueError, match="dtype"):
        decode_request_proto(p)

    # Shape mismatch
    p = _clone()
    p.prompt_embeds.embeds.shape[:] = [1, 8]
    with pytest.raises(ValueError, match="shape"):
        decode_request_proto(p)

    # Non-host storage (cuda_ipc) rejected
    p = _clone()
    p.prompt_embeds.embeds.cuda_ipc.device = 0
    with pytest.raises(ValueError, match="host tensor"):
        decode_request_proto(p)

    # Non-finite payload inside wire inline bytes rejected on decode
    p = _clone()
    inf_rows = rows.clone()
    inf_rows[1, 0] = float("inf")
    p.prompt_embeds.embeds.inline_bytes = inf_rows.numpy().tobytes()
    with pytest.raises(ValueError, match="finite"):
        decode_request_proto(p)

    # Finite payload that differs from the unchanged identity is rejected on decode
    decoded_control = decode_request_proto(_clone())
    assert decoded_control.prompt_embeds is not None
    assert torch.equal(decoded_control.prompt_embeds.embeds, rows)
    p = _clone()
    changed_rows = rows.clone()
    changed_rows[1, 0] = 9.0
    p.prompt_embeds.embeds.inline_bytes = changed_rows.numpy().tobytes()
    with pytest.raises(ValueError, match="row_digests"):
        decode_request_proto(p)

    # Prompt-tail omitted tokens with prompt_embeds rejected on decode
    p = _clone()
    p.phase = pb.common_pb2.PHASE_GENERATION_ONLY
    p.disagg.handoff.handoff_bytes = pb.disagg_pb2.KvHandoff(
        first_gen_tokens=[1], opaque_state=b"op"
    ).SerializeToString()
    p.disagg.prompt_tail_omitted_tokens = 1
    with pytest.raises(ValueError, match="Prompt-tail"):
        decode_request_proto(p)

    # prefer_torch=False decodes valid prompt_embeds as torch.Tensor while keeping other tensors numpy.
    import numpy as np

    from tensorrt_llm.inputs.multimodal import MultimodalParams

    mm_tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    req_np = GenerationRequest(
        token_ids,
        SamplingParams(max_tokens=4),
        multimodal_params=MultimodalParams(
            multimodal_data={"image": {"pixel_values": mm_tensor}},
        ),
        prompt_embeds=embeds,
    ).set_id(726)
    cmsg_np = encode_generation_requests([req_np])
    (dec_np,) = decode_submit_batch(cmsg_np, prefer_torch=False)
    assert isinstance(dec_np.prompt_embeds, PromptEmbeds)
    assert isinstance(dec_np.prompt_embeds.embeds, torch.Tensor)
    assert torch.equal(dec_np.prompt_embeds.embeds, embeds.embeds)
    assert dec_np.mm is not None
    assert isinstance(dec_np.mm["model_inputs"]["image.pixel_values"], np.ndarray)

    # Direct decode_request_proto(..., unlink_shm=True) unlinks SHM even when identity check fails
    # before decode_tensor() runs (across FP16, BF16, FP32).
    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc

    for dt in (torch.float16, torch.bfloat16, torch.float32):
        toks_dt, pe_dt = build_prompt_embeds(None, torch.arange(16, dtype=dt).reshape(2, 8))
        cmsg_shm = encode_generation_requests(
            [
                GenerationRequest(
                    toks_dt, SamplingParams(max_tokens=4), prompt_embeds=pe_dt
                ).set_id(727)
            ],
            max_inline_bytes=0,
        )
        proto_shm = cmsg_shm.submit_batch.requests[0]
        shm_loc = proto_shm.prompt_embeds.embeds.shm
        try:
            assert proto_shm.prompt_embeds.embeds.WhichOneof("location") == "shm"
            shm_path = wc._shm_path_for_name(shm_loc.name)
            assert shm_path.exists()
            proto_shm.prompt_embeds.identity.digest = (
                bytes([proto_shm.prompt_embeds.identity.digest[0] ^ 1])
                + proto_shm.prompt_embeds.identity.digest[1:]
            )
            with pytest.raises(ValueError, match="digest"):
                decode_request_proto(proto_shm, unlink_shm=True)
            assert not shm_path.exists()
        finally:
            if proto_shm.prompt_embeds.embeds.WhichOneof("location") == "shm":
                wc.unlink_shm(shm_loc)

    # Early failure in decode_request_disagg() (tampered handoff identity) also unlinks Request SHM.
    from tensorrt_llm.executor.zmq_wire.prompt_embeds_codec import encode_prompt_embeds_identity

    toks_h, pe_h = build_prompt_embeds(None, torch.arange(16, dtype=torch.float32).reshape(2, 8))
    cmsg_h = encode_generation_requests(
        [GenerationRequest(toks_h, SamplingParams(max_tokens=4), prompt_embeds=pe_h).set_id(728)],
        max_inline_bytes=0,
    )
    proto_h = cmsg_h.submit_batch.requests[0]
    shm_loc_h = proto_h.prompt_embeds.embeds.shm
    try:
        shm_path_h = wc._shm_path_for_name(shm_loc_h.name)
        assert shm_path_h.exists()
        bad_id = encode_prompt_embeds_identity(pe_h)
        bad_id.digest = bytes([bad_id.digest[0] ^ 1]) + bad_id.digest[1:]
        proto_h.phase = pb.common_pb2.PHASE_GENERATION_ONLY
        proto_h.disagg.handoff.handoff_bytes = pb.disagg_pb2.KvHandoff(
            first_gen_tokens=[1], opaque_state=b"op-728", prompt_embeds=bad_id
        ).SerializeToString()
        with pytest.raises(ValueError, match="digest"):
            decode_request_proto(proto_h, unlink_shm=True)
        assert not shm_path_h.exists()
    finally:
        if proto_h.prompt_embeds.embeds.WhichOneof("location") == "shm":
            wc.unlink_shm(shm_loc_h)

    # Early failure on missing Request.handle also unlinks Request SHM.
    toks_nh, pe_nh = build_prompt_embeds(None, torch.arange(16, dtype=torch.float32).reshape(2, 8))
    cmsg_nh = encode_generation_requests(
        [GenerationRequest(toks_nh, SamplingParams(max_tokens=4), prompt_embeds=pe_nh).set_id(731)],
        max_inline_bytes=0,
    )
    proto_nh = cmsg_nh.submit_batch.requests[0]
    shm_loc_nh = proto_nh.prompt_embeds.embeds.shm
    try:
        shm_path_nh = wc._shm_path_for_name(shm_loc_nh.name)
        assert shm_path_nh.exists()
        proto_nh.ClearField("handle")
        with pytest.raises(ValueError, match="missing required handle"):
            decode_request_proto(proto_nh, unlink_shm=True)
        assert not shm_path_nh.exists()
    finally:
        if proto_nh.prompt_embeds.embeds.WhichOneof("location") == "shm":
            wc.unlink_shm(shm_loc_nh)

    # Mixed VLM + prompt_embeds + external tensor handle rollback cleans up SHM and restores
    # popped REBUILD_LOCAL tokens on both batch encode failure and post-encode send rollback.
    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
    from tensorrt_llm._torch.shared_tensor.shared_tensor import (
        _LocalTensorStore,
        _SharedTensorRebuildMethodRegistry,
    )
    from tensorrt_llm.executor.zmq_wire.codec import (
        capture_encode_rollback,
        shm_locations_in,
        unlink_untracked_shm,
    )

    toks_mix, pe_mix = build_prompt_embeds(
        None, torch.arange(16, dtype=torch.float32).reshape(2, 8)
    )
    local_vlm_tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    local_vlm_token = _LocalTensorStore.stash(local_vlm_tensor)
    local_vlm_handle = {
        "method_key": _SharedTensorRebuildMethodRegistry.REBUILD_LOCAL,
        "local_token": local_vlm_token,
        "producer_pid": os.getpid(),
    }
    mix_req = GenerationRequest(
        toks_mix,
        SamplingParams(max_tokens=4),
        multimodal_params=MultimodalParams(
            multimodal_data={"image": {"pixel_values": local_vlm_handle}}
        ),
        prompt_embeds=pe_mix,
    ).set_id(729)
    bad_tail_req = GenerationRequest(
        [1, 2],
        SamplingParams(max_tokens=4),
        prompt_adapter_request=types.SimpleNamespace(id=1),
    ).set_id(730)
    mix_created: list[Path] = []
    orig_write = wc.write_shm_bytes

    def _track_write(data: bytes, *args: object, **kwargs: object) -> object:
        loc = orig_write(data, *args, **kwargs)
        mix_created.append(wc._shm_path_for_name(loc.name))
        return loc

    wc.write_shm_bytes = _track_write
    try:
        with pytest.raises(Exception):
            encode_generation_requests([mix_req, bad_tail_req], max_inline_bytes=0)
        assert len(mix_created) >= 2
        assert all(not p.exists() for p in mix_created)

        # REBUILD_LOCAL handle was restored intact so a subsequent encode succeeds!
        mix_created.clear()
        with capture_encode_rollback() as rb_journal:
            cmsg_ok = encode_generation_requests([mix_req], max_inline_bytes=0)
        assert len(mix_created) >= 2
        assert all(p.exists() for p in mix_created)
        rb_journal.rollback()
        unlink_untracked_shm(shm_locations_in(cmsg_ok))
        assert all(not p.exists() for p in mix_created)
        assert (
            SharedTensorContainer.from_dict(local_vlm_handle).get_local_view() is local_vlm_tensor
        )
    finally:
        wc.write_shm_bytes = orig_write
        _LocalTensorStore.pop(local_vlm_token)
        for shm_path in mix_created:
            try:
                shm_path.unlink(missing_ok=True)
            except OSError:
                pass

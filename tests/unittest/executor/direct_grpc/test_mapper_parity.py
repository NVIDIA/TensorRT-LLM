# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parity and validation tests for direct request_mapper vs zmq_wire request reconstruction."""

from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path

import pytest

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.executor.grpc import request_mapper as direct_mapper
from tensorrt_llm.executor.zmq_wire import codec as zmq_codec
from tensorrt_llm.executor.zmq_wire import worker_bridge as zmq_worker_bridge
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only

# SamplingParams fields where the direct rank-0 mapper intentionally differs from zmq_wire:
# - include_stop_str_in_output: direct path preserves matched stop tokens for frontend trimming.
# - bad / stop: placeholder strings carry the engine.v1 label while _bad_word_ids/_stop_word_ids match.
_INTENDED_SP_DIFF_FIELDS = frozenset({"include_stop_str_in_output", "bad", "stop"})


def _build_rich_request(
    *,
    handle: int = 7,
    use_beam: bool = False,
    num_sequences: int = 1,
    logprobs_k: int | None = None,
    guided_kind: str | None = None,
    multi_stop: bool = False,
) -> pb.request_pb2.Request:
    req = pb.request_pb2.Request(
        handle=handle,
        prompt_tokens=[11, 22, 33, 44],
        streaming=True,
        arrival_time_ns=123_456_000,
    )
    req.sampling.temperature = 0.8
    req.sampling.top_k = 40
    req.sampling.top_p = 0.92
    req.sampling.min_p = 0.05
    req.sampling.seed = 2026
    req.sampling.repetition_penalty = 1.1
    req.sampling.presence_penalty = 0.2
    req.sampling.frequency_penalty = 0.1
    req.sampling.no_repeat_ngram_size = 3
    if use_beam:
        req.sampling.use_beam_search = True
        req.sampling.beam_width = 3
        req.sampling.num_return_beams = 2
        req.sampling.length_penalty = 1.2
    else:
        req.sampling.num_sequences = num_sequences
    lb = req.sampling.logit_bias.add()
    lb.token_id = 42
    lb.bias = -1.5

    req.stop.max_tokens = 64
    req.stop.min_tokens = 4
    req.stop.end_id = 2
    req.stop.pad_id = 0
    req.stop.ignore_eos = False
    seq1 = req.stop.sequences.add()
    seq1.tokens.extend([99, 100] if multi_stop else [99])
    bseq = req.stop.bad_sequences.add()
    bseq.tokens.extend([88, 89])

    if logprobs_k is not None:
        req.output.logprobs = logprobs_k
        req.output.logprob_rank = False

    if guided_kind == "json_schema":
        req.guided.json_schema = json.dumps({"type": "object"})
    elif guided_kind == "regex":
        req.guided.regex = r"[a-z]+"
    elif guided_kind == "choice":
        req.guided.choice.choices.extend(["yes", "no"])

    req.lora.adapter_id = 9
    req.lora.name = "adapter-nine"
    req.lora.path = "/tmp/lora9"
    req.lora.format = pb.common_pb2.LORA_FORMAT_HF

    req.sched.priority = 0.75
    req.sched.attention_dp_rank = 1
    req.sched.attention_dp_relax = True
    req.sched.conversation_id = "conv-abc"

    req.kv.cache_salt = "salt-42"
    req.kv.hints.protocol_version = "1"
    req.kv.hints.message_id = "msg-1"
    act = req.kv.hints.actions.add()
    act.action_id = "a1"
    act.action_type = "pin"
    act.action_version = "1"
    act.payload = json.dumps({"ttl": 10}).encode("utf-8")

    req.trace.traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    req.trace.tracestate = "vendor=1"
    return req


def test_direct_mapper_has_zero_zmq_wire_dependency() -> None:
    mapper_path = Path(direct_mapper.__file__)
    tree = ast.parse(mapper_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "zmq" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "zmq" not in mod


@pytest.mark.parametrize(
    ("use_beam", "num_sequences", "logprobs_k", "guided_kind", "multi_stop"),
    [
        (False, 1, None, None, False),
        (False, 3, 5, "json_schema", False),
        (False, 1, 0, "regex", False),
        (False, 1, None, "choice", True),
        (True, 1, 2, None, False),
    ],
)
def test_direct_mapper_matches_zmq_wire_request_reconstruction(
    use_beam: bool,
    num_sequences: int,
    logprobs_k: int | None,
    guided_kind: str | None,
    multi_stop: bool,
) -> None:
    proto = _build_rich_request(
        use_beam=use_beam,
        num_sequences=num_sequences,
        logprobs_k=logprobs_k,
        guided_kind=guided_kind,
        multi_stop=multi_stop,
    )
    mapped = direct_mapper.map_request_proto(proto)
    direct_req = mapped.generation_request
    zmq_req = zmq_worker_bridge._reconstruct_generation_request(
        zmq_codec.decode_request_proto(proto)
    )

    # Direct mapper deliberately leaves id=None for DirectWorkerAdapter worker-unique client_id.
    assert direct_req.id is None
    assert direct_req.prompt_token_ids == zmq_req.prompt_token_ids
    assert direct_req.streaming == zmq_req.streaming
    assert direct_req.cache_salt == zmq_req.cache_salt
    assert direct_req.priority == pytest.approx(zmq_req.priority)
    assert direct_req.arrival_time is not None
    assert direct_req.arrival_time == zmq_req.arrival_time
    assert direct_req.trace_headers == zmq_req.trace_headers
    assert direct_req.kv_hints == zmq_req.kv_hints

    dsp = direct_req.sampling_params
    zsp = zmq_req.sampling_params
    assert dsp.detokenize is False
    assert dsp.include_stop_str_in_output is True
    assert zsp.include_stop_str_in_output is False
    assert dsp.logprobs_simple_format is (logprobs_k == 0 and not use_beam)
    if guided_kind is not None:
        assert dsp.guided_decoding is not None
    if use_beam:
        assert dsp.length_penalty == pytest.approx(1.2)
    if multi_stop:
        assert dsp._stop_word_ids == [[99, 100]]
    else:
        assert dsp.stop_token_ids == [99]

    for sp_field in dataclasses.fields(SamplingParams):
        name = sp_field.name
        if name in _INTENDED_SP_DIFF_FIELDS:
            if name in ("bad", "stop"):
                d_val = getattr(dsp, name)
                z_val = getattr(zsp, name)
                assert (d_val is None) == (z_val is None), (
                    f"SamplingParams.{name} presence mismatch"
                )
                if isinstance(d_val, list) and isinstance(z_val, list):
                    assert len(d_val) == len(z_val)
                    assert all(isinstance(s, str) and s for s in d_val)
            continue
        assert getattr(dsp, name) == getattr(zsp, name), f"SamplingParams.{name} mismatch"

    assert direct_req.lora_request is not None and zmq_req.lora_request is not None
    assert direct_req.lora_request.lora_int_id == zmq_req.lora_request.lora_int_id
    assert direct_req.lora_request.lora_name == zmq_req.lora_request.lora_name
    assert direct_req.scheduling_params == zmq_req.scheduling_params
    assert direct_req.conversation_params == zmq_req.conversation_params


def test_direct_mapper_prompt_tokens_override_and_bytes_entrypoint() -> None:
    proto = pb.request_pb2.Request(handle=99, prompt_tokens=[1, 2, 3], streaming=False)
    mapped = direct_mapper.map_request_bytes(
        proto.SerializeToString(),
        prompt_tokens_override=(10, 20, 30, 40),
    )
    assert mapped.meta.handle == 99
    assert mapped.meta.prompt_len == 4
    assert mapped.meta.streaming is False
    assert mapped.generation_request.prompt_token_ids == [10, 20, 30, 40]
    assert mapped.generation_request.id is None


def test_direct_mapper_rejects_unsupported_mm_disagg_and_external_tensors() -> None:
    """Direct aggregated mapper must reject multimodal, disaggregated, and external-tensor inputs."""
    base_ok = pb.request_pb2.Request(
        handle=1,
        prompt_tokens=[10, 20],
        streaming=True,
        stop=pb.request_pb2.StopParams(end_id=2),
    )
    base_ok.mm.mode = pb.request_pb2.MULTIMODAL_MODE_NONE
    assert direct_mapper.map_request_proto(base_ok).meta.handle == 1

    req_mm = pb.request_pb2.Request(
        handle=2,
        prompt_tokens=[10, 20],
        stop=pb.request_pb2.StopParams(end_id=2),
    )
    req_mm.mm.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    with pytest.raises(ValueError):
        direct_mapper.map_request_proto(req_mm)

    req_phase = pb.request_pb2.Request(
        handle=3,
        prompt_tokens=[10, 20],
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        stop=pb.request_pb2.StopParams(end_id=2),
    )
    with pytest.raises(ValueError):
        direct_mapper.map_request_proto(req_phase)

    req_disagg = pb.request_pb2.Request(
        handle=4,
        prompt_tokens=[10, 20],
        stop=pb.request_pb2.StopParams(end_id=2),
    )
    req_disagg.disagg.request_id = 12345
    with pytest.raises(ValueError):
        direct_mapper.map_request_proto(req_disagg)

    req_ext = pb.request_pb2.Request(
        handle=5,
        prompt_tokens=[10, 20],
        stop=pb.request_pb2.StopParams(end_id=2),
        accepts_external_tensor_results=True,
    )
    mapped_ext = direct_mapper.map_request_proto(req_ext)
    assert mapped_ext.meta.handle == 5
    assert mapped_ext.generation_request._accepts_external_tensor_results is False

    req_pe = pb.request_pb2.Request(
        handle=6,
        prompt_tokens=[10, 20],
        stop=pb.request_pb2.StopParams(end_id=2),
    )
    req_pe.prompt_embeds.hidden_size = 8
    with pytest.raises(ValueError, match="prompt_embeds"):
        direct_mapper.map_request_proto(req_pe)

    req_eh = pb.request_pb2.Request(
        handle=7,
        prompt_tokens=[10, 20],
        stop=pb.request_pb2.StopParams(end_id=2),
    )
    req_eh.encoder_handoff.handoff_bytes = b"enc"
    with pytest.raises(ValueError, match="encoder_handoff"):
        direct_mapper.map_request_proto(req_eh)


def test_whisper_suppress_token_ids_parity_and_validation() -> None:
    """Direct mapper must match zmq_wire Whisper token suppression semantics and bounds checks."""
    from types import SimpleNamespace

    from tensorrt_llm._whisper_logits import _WhisperSuppressTokensLogitsProcessor

    req = pb.request_pb2.Request(
        handle=77,
        prompt_tokens=[10, 20],
        streaming=True,
        stop=pb.request_pb2.StopParams(
            end_id=2,
            begin_suppress_token_ids=[7, 9, 7],
            suppress_token_ids=[3, 5, 3],
        ),
    )
    fake_worker = SimpleNamespace(vocab_size=128, engine=None)
    direct_req = direct_mapper.map_request_proto(req, vocab_size=128).generation_request
    zmq_req = zmq_worker_bridge._reconstruct_generation_request(
        zmq_codec.decode_request_proto(req), worker=fake_worker
    )

    direct_lps = direct_req.sampling_params.logits_processor
    zmq_lps = zmq_req.sampling_params.logits_processor
    assert isinstance(direct_lps, list) and len(direct_lps) == 1
    assert isinstance(zmq_lps, list) and len(zmq_lps) == 1
    assert isinstance(direct_lps[0], _WhisperSuppressTokensLogitsProcessor)
    assert direct_lps[0].suppress_token_ids == zmq_lps[0].suppress_token_ids == (3, 5)
    assert direct_lps[0].begin_suppress_token_ids == zmq_lps[0].begin_suppress_token_ids == (7, 9)
    assert direct_req.sampling_params._begin_suppress_token_ids == ()
    assert zmq_req.sampling_params._begin_suppress_token_ids == ()

    for field, bad_ids in (
        ("begin_suppress_token_ids", [-1]),
        ("begin_suppress_token_ids", [128]),
        ("suppress_token_ids", [-2]),
        ("suppress_token_ids", [200]),
    ):
        bad_req = pb.request_pb2.Request(
            handle=78,
            prompt_tokens=[10, 20],
            stop=pb.request_pb2.StopParams(end_id=2, **{field: bad_ids}),
        )
        with pytest.raises(ValueError, match=field):
            direct_mapper.map_request_proto(bad_req, vocab_size=128)
        with pytest.raises(ValueError, match=field):
            zmq_worker_bridge._reconstruct_generation_request(
                zmq_codec.decode_request_proto(bad_req), worker=fake_worker
            )

    for field in ("begin_suppress_token_ids", "suppress_token_ids"):
        oversized_req = pb.request_pb2.Request(
            handle=79,
            prompt_tokens=[10, 20],
            stop=pb.request_pb2.StopParams(end_id=2, **{field: [1] * 4097}),
        )
        with pytest.raises(ValueError, match="maximum length"):
            direct_mapper.map_request_proto(oversized_req, vocab_size=128)
        with pytest.raises(ValueError, match="maximum length"):
            zmq_worker_bridge._reconstruct_generation_request(
                zmq_codec.decode_request_proto(oversized_req), worker=fake_worker
            )

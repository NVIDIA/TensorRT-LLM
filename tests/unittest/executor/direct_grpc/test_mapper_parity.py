# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DR-10=B dual-track parity tests: direct request_mapper vs zmq_wire.codec.request_from_proto."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.executor.grpc import request_mapper as direct_mapper
from tensorrt_llm.executor.zmq_wire import codec as zmq_codec
from tensorrt_llm.executor.zmq_wire import worker_bridge as zmq_worker_bridge

pytestmark = pytest.mark.cpu_only


def _build_rich_request(
    *,
    handle: int = 7,
    use_beam: bool = False,
    num_sequences: int = 1,
    logprobs_k: int | None = None,
    guided_kind: str | None = None,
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
    seq1.tokens.extend([99])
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
    ("use_beam", "num_sequences", "logprobs_k", "guided_kind"),
    [
        (False, 1, None, None),
        (False, 3, 5, "json_schema"),
        (False, 1, 0, "regex"),
        (False, 1, None, "choice"),
        (True, 1, 2, None),
    ],
)
def test_direct_mapper_matches_zmq_wire_request_from_proto(
    use_beam: bool,
    num_sequences: int,
    logprobs_k: int | None,
    guided_kind: str | None,
) -> None:
    proto = _build_rich_request(
        use_beam=use_beam,
        num_sequences=num_sequences,
        logprobs_k=logprobs_k,
        guided_kind=guided_kind,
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
    assert direct_req.trace_headers == zmq_req.trace_headers
    assert direct_req.kv_hints == zmq_req.kv_hints

    dsp = direct_req.sampling_params
    zsp = zmq_req.sampling_params
    assert dsp.detokenize is False
    assert dsp.include_stop_str_in_output is True
    for attr in (
        "n",
        "best_of",
        "use_beam_search",
        "max_tokens",
        "min_tokens",
        "end_id",
        "pad_id",
        "ignore_eos",
        "temperature",
        "top_k",
        "top_p",
        "min_p",
        "seed",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "no_repeat_ngram_size",
        "logprobs",
        "stop_token_ids",
        "embedding_bias",
    ):
        assert getattr(dsp, attr) == getattr(zsp, attr), f"SamplingParams.{attr} mismatch"

    assert getattr(dsp, "_bad_word_ids", None) == getattr(zsp, "_bad_word_ids", None)
    assert direct_req.lora_request is not None and zmq_req.lora_request is not None
    assert direct_req.lora_request.lora_int_id == zmq_req.lora_request.lora_int_id
    assert direct_req.lora_request.lora_name == zmq_req.lora_request.lora_name
    assert direct_req.scheduling_params == zmq_req.scheduling_params
    assert direct_req.conversation_params == zmq_req.conversation_params


def test_direct_mapper_prompt_tokens_override_and_bytes_entrypoint() -> None:
    proto = pb.request_pb2.Request(handle=99, prompt_tokens=[1, 2, 3], streaming=False)
    mapped = direct_mapper.map_request_bytes(
        proto.SerializeToString(),
        prompt_tokens_override=[10, 20, 30, 40],
    )
    assert mapped.meta.handle == 99
    assert mapped.meta.prompt_len == 4
    assert mapped.meta.streaming is False
    assert mapped.generation_request.prompt_token_ids == [10, 20, 30, 40]
    assert mapped.generation_request.id is None

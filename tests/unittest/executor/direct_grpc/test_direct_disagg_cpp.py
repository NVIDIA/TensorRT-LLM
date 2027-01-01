# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for C++20 disaggWire, SignedHandoff/RendezvousTicket, ReleaseHandoffs, and 3-point decoupling."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import struct
import threading
from types import ModuleType, SimpleNamespace
from typing import Protocol, cast

import grpc
import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.disaggregated_params import MIN_GLOBAL_ID
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.grpc.direct_adapter import DirectResponseItem, DirectWorkerAdapter
from tensorrt_llm.executor.grpc.direct_runtime import DirectRuntime, DirectSessionSink
from tensorrt_llm.executor.grpc.disagg_handoff import DisaggHandoffConfig, DisaggHandoffManager
from tensorrt_llm.executor.grpc.request_mapper import (
    RequestMappingMeta,
    _decode_first_token_logprobs,
    encode_first_token_logprobs,
    map_request_bytes,
    map_request_proto,
)
from tensorrt_llm.executor.grpc.server import (
    DirectGrpcEngineServer,
    DirectGrpcServerConfig,
    build_default_capabilities,
)
from tensorrt_llm.executor.logprobs import Logprob
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

# Exact golden SignedHandoff MAC vector matching test_engine_grpc_handoff.py.
_GOLDEN_HANDOFF_BYTES = bytes.fromhex("09010000000000000012066374782d3031")
_GOLDEN_KEY = bytes.fromhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f")
_GOLDEN_KEY_ID = "k2026-01"
_GOLDEN_SIGNED_MAC_HEX = "8c5a66182ae6b6b7173cf9410263ffc1805f9e548b18b76862cdf7bd4f984b22"


class _AsyncBidiStream(Protocol):
    async def write(self, msg: pb.session_pb2.ClientMessage) -> None: ...
    async def read(self) -> pb.session_pb2.ServerMessage: ...
    def cancel(self) -> bool: ...


class _FakeContextPhaseParams:
    def __init__(
        self,
        *,
        first_gen_tokens: list[int],
        opaque_state: bytes,
        disagg_info_endpoint: str,
        req_id: int = 0,
        draft_tokens: list[int] | None = None,
    ) -> None:
        self.first_gen_tokens = first_gen_tokens
        self.opaque_state = opaque_state
        self.disagg_info_endpoint = disagg_info_endpoint
        self.req_id = req_id
        self.draft_tokens: list[int] = list(draft_tokens) if draft_tokens else []
        self.ctx_dp_rank = 0


def _make_llm_response(
    client_id: int,
    tokens: list[int],
    *,
    is_final: bool = True,
    finish_reason: tllm.FinishReason | None = None,
    error_msg: str = "",
    opaque_state: bytes = b"nixl-opaque-v1",
    ctx_endpoint: str = "127.0.0.1:9911",
    include_context_params: bool = True,
    first_gen_log_probs: object = None,
    log_probs: object = None,
    remote_tail_start: int | None = None,
    draft_tokens: list[int] | None = None,
) -> LlmResponse:
    if error_msg:
        return LlmResponse(client_id, error_msg=error_msg, client_id=client_id)
    t_res = tllm.Result()
    t_res.is_final = is_final
    t_res.is_sequence_final = is_final
    t_res.output_token_ids = [list(tokens)]
    t_res.sequence_index = 0
    t_res.decoding_iter = 1
    t_res.finish_reasons = [
        finish_reason
        if finish_reason is not None
        else (tllm.FinishReason.END_ID if is_final else tllm.FinishReason.NOT_FINISHED)
    ]
    py_res = PyResult(prompt_len=3, max_new_tokens=16, return_log_probs=False)
    llm_res = LlmResult(t_res, py_res, is_final=is_final)
    setattr(llm_res, "cached_tokens", 2)
    if include_context_params:
        setattr(
            llm_res,
            "context_phase_params",
            _FakeContextPhaseParams(
                first_gen_tokens=list(tokens),
                opaque_state=opaque_state,
                disagg_info_endpoint=ctx_endpoint,
                req_id=client_id,
                draft_tokens=draft_tokens,
            ),
        )
    if first_gen_log_probs is not None:
        setattr(llm_res, "first_gen_log_probs", first_gen_log_probs)
    if log_probs is not None:
        setattr(llm_res, "log_probs", log_probs)
    if remote_tail_start is not None:
        setattr(llm_res, "remote_tail_start", remote_tail_start)
    return LlmResponse(client_id, result=llm_res, client_id=client_id)


class _FakeDisaggWorker:
    """Minimal rank-0 BaseWorker double supporting context_only & generation_only requests."""

    def __init__(
        self,
        *,
        hold_context: bool = False,
        gen_error: str = "",
        supports_release: bool = True,
    ) -> None:
        self.result_queue: object | None = None
        self.postproc_queues: object | None = None
        self.frontend_result_queues: object | None = None
        self.engine: object | None = None
        self.llm_args = None
        self.max_seq_len = 256
        self.vocab_size = 512
        self._lock = threading.Lock()
        self._next_cid = 100
        self._hold_context = hold_context
        self._gen_error = gen_error
        self._supports_release = supports_release
        self._held: dict[int, GenerationRequest] = {}
        self.aborted_cids: list[int] = []
        self.released_handoffs: list[int] = []

    def supports_logical_context_cancellation(self) -> bool:
        return self._supports_release

    def set_result_queue(self, queue: object) -> None:
        self.result_queue = queue

    def _get_next_client_id(self) -> int:
        with self._lock:
            self._next_cid += 1
            return self._next_cid

    def _pop_result(self, client_id: int) -> None:
        with self._lock:
            self._held.pop(client_id, None)

    def release_handoff(self, disagg_request_id: int) -> None:
        with self._lock:
            self.released_handoffs.append(int(disagg_request_id))

    def abort_request(self, client_id: int) -> None:
        with self._lock:
            self.aborted_cids.append(int(client_id))
            self._held.pop(client_id, None)
        q = self.result_queue
        if q is not None and hasattr(q, "put"):
            q.put(
                [
                    _make_llm_response(
                        client_id,
                        [],
                        is_final=True,
                        finish_reason=tllm.FinishReason.CANCELLED,
                        include_context_params=False,
                    )
                ]
            )

    def complete_held(self, client_id: int) -> None:
        with self._lock:
            self._held.pop(client_id, None)
        q = self.result_queue
        assert q is not None and hasattr(q, "put")
        q.put(
            [
                _make_llm_response(
                    client_id,
                    [77],
                    is_final=True,
                    finish_reason=tllm.FinishReason.NOT_FINISHED,
                    include_context_params=True,
                )
            ]
        )

    def submit(self, request: GenerationRequest) -> None:
        cid = int(request.id or 0)
        dp = getattr(request, "disaggregated_params", None)
        req_type = getattr(dp, "request_type", None)
        if req_type == "context_only" and self._hold_context:
            with self._lock:
                self._held[cid] = request
            return
        q = self.result_queue
        assert q is not None and hasattr(q, "put")
        if req_type == "generation_only" and self._gen_error:
            q.put([_make_llm_response(cid, [], error_msg=self._gen_error)])
            return
        is_ctx = req_type == "context_only"
        q.put(
            [
                _make_llm_response(
                    cid,
                    [42] if is_ctx else [42, 43],
                    is_final=True,
                    finish_reason=(
                        tllm.FinishReason.NOT_FINISHED if is_ctx else tllm.FinishReason.END_ID
                    ),
                    include_context_params=is_ctx,
                )
            ]
        )


def _disagg_caps(
    *, require_hmac: bool = True, key_id: str = "k1"
) -> pb.capabilities_pb2.Capabilities:
    caps = build_default_capabilities(vocab_size=512, max_seq_len=256)
    del caps.disagg.phases[:]
    caps.disagg.phases.extend(
        [
            pb.common_pb2.PHASE_AGGREGATED,
            pb.common_pb2.PHASE_CONTEXT_ONLY,
            pb.common_pb2.PHASE_GENERATION_ONLY,
        ]
    )
    caps.disagg.instance_id = "ctx-inst-0"
    caps.disagg.transfer_backend = "NIXL"
    caps.disagg.max_handoff_bytes = 65536
    caps.disagg.schedule_styles.extend(
        [
            pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
            pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
        ]
    )
    if require_hmac:
        caps.disagg.integrity.scheme = pb.capabilities_pb2.INTEGRITY_SCHEME_HMAC_SHA256
        caps.disagg.integrity.key_ids.append(key_id)
    return caps


def test_cpp_sha256_hmac_and_golden_signed_handoff_parity(svc_mod: ModuleType) -> None:
    """C++ disaggWire SHA-256 and HMAC-SHA256 match hashlib/hmac and golden SignedHandoff vector."""
    for payload in (b"", b"abc", b"x" * 64, b"y" * 129, bytes(range(256))):
        assert svc_mod.sha256_bytes(payload) == hashlib.sha256(payload).digest()
        assert (
            svc_mod.hmac_sha256_bytes(_GOLDEN_KEY, payload)
            == hmac.new(_GOLDEN_KEY, payload, hashlib.sha256).digest()
        )
    # Long key (> 64 bytes) exercises RFC 2104 key hashing branch.
    long_key = b"K" * 100
    assert (
        svc_mod.hmac_sha256_bytes(long_key, b"disagg-test")
        == hmac.new(long_key, b"disagg-test", hashlib.sha256).digest()
    )

    domain = b"trtllm.engine.v1.SignedHandoff\x00"
    mac_input = (
        domain
        + struct.pack("<I", len(_GOLDEN_KEY_ID))
        + _GOLDEN_KEY_ID.encode("utf-8")
        + _GOLDEN_HANDOFF_BYTES
    )
    computed = svc_mod.hmac_sha256_bytes(_GOLDEN_KEY, mac_input)
    assert computed.hex() == _GOLDEN_SIGNED_MAC_HEX

    # Verify SignedHandoff directly over raw golden bytes without re-encoding.
    signed = pb.disagg_pb2.SignedHandoff(
        handoff_bytes=_GOLDEN_HANDOFF_BYTES,
        mac=bytes.fromhex(_GOLDEN_SIGNED_MAC_HEX),
        key_id=_GOLDEN_KEY_ID,
    )
    ok, code, _field, _msg, unpacked = svc_mod.verify_and_unpack_handoff_bytes(
        signed.SerializeToString(),
        {_GOLDEN_KEY_ID: _GOLDEN_KEY},
        True,
        65536,
    )
    assert ok and code == 0
    kv = pb.disagg_pb2.KvHandoff()
    kv.ParseFromString(unpacked)
    assert kv.disagg_request_id == 1 and kv.ctx_instance_id == "ctx-01"

    # Tampering a single byte must fail with HANDOFF_INVALID (102).
    tampered = pb.disagg_pb2.SignedHandoff(
        handoff_bytes=bytes.fromhex("09020000000000000012066374782d3031"),
        mac=bytes.fromhex(_GOLDEN_SIGNED_MAC_HEX),
        key_id=_GOLDEN_KEY_ID,
    )
    ok_bad, code_bad, _, _, _ = svc_mod.verify_and_unpack_handoff_bytes(
        tampered.SerializeToString(),
        {_GOLDEN_KEY_ID: _GOLDEN_KEY},
        True,
        65536,
    )
    assert not ok_bad
    assert code_bad == int(pb.common_pb2.ERROR_CODE_HANDOFF_INVALID)


def test_cpp_rendezvous_ticket_and_request_digest_v1_parity(svc_mod: ModuleType) -> None:
    """RendezvousTicket HMAC/expiry and canonical request_digest v1 match protocol contracts."""
    now_ms = 1_700_000_000_000
    ticket = pb.disagg_pb2.RendezvousTicket(
        ctx_instance_id="ctx-inst-0",
        transfer_backend="NIXL",
        attention_dp_rank=2,
        endpoint="127.0.0.1:19000",
        issued_at_unix_ms=now_ms,
        ttl_ms=5000,
    )
    signed_raw = svc_mod.sign_rendezvous_ticket_bytes(
        ticket.SerializeToString(), _GOLDEN_KEY_ID, _GOLDEN_KEY
    )
    ok, code, _, _ = svc_mod.verify_rendezvous_ticket_bytes(
        signed_raw, {_GOLDEN_KEY_ID: _GOLDEN_KEY}, True, now_ms + 1000, 30000
    )
    assert ok and code == 0

    # Expired ticket must fail with HANDOFF_INVALID (102).
    ok_exp, code_exp, _, _ = svc_mod.verify_rendezvous_ticket_bytes(
        signed_raw, {_GOLDEN_KEY_ID: _GOLDEN_KEY}, True, now_ms + 50000, 1000
    )
    assert not ok_exp and code_exp == int(pb.common_pb2.ERROR_CODE_HANDOFF_INVALID)

    # Request digest v1 must match wire_codec and ignore handle / streaming differences.
    req_a = pb.request_pb2.Request(
        handle=1,
        prompt_tokens=[10, 20, 30],
        streaming=True,
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        sampling=pb.request_pb2.SamplingParams(temperature=0.7, top_p=0.9),
        stop=pb.request_pb2.StopParams(max_tokens=16),
    )
    req_b = pb.request_pb2.Request()
    req_b.CopyFrom(req_a)
    req_b.handle = 999
    req_b.streaming = False
    req_b.phase = pb.common_pb2.PHASE_GENERATION_ONLY
    digest_a = svc_mod.compute_request_digest_v1_bytes(req_a.SerializeToString())
    digest_b = svc_mod.compute_request_digest_v1_bytes(req_b.SerializeToString())
    assert len(digest_a) == 32
    assert digest_a == digest_b

    req_c = pb.request_pb2.Request()
    req_c.CopyFrom(req_a)
    req_c.prompt_tokens.append(31)
    assert svc_mod.compute_request_digest_v1_bytes(req_c.SerializeToString()) != digest_a

    req_d = pb.request_pb2.Request()
    req_d.CopyFrom(req_a)
    req_d.sampling.temperature = 0.2
    assert svc_mod.compute_request_digest_v1_bytes(req_d.SerializeToString()) != digest_a


def test_cpp_disagg_error_code_100_to_109_matrix(svc_mod: ModuleType) -> None:
    """Validate complete ErrorCode 100..109 admission and runtime classification coverage."""
    caps_no_disagg = build_default_capabilities(vocab_size=512, max_seq_len=256)
    req_ctx = pb.request_pb2.Request(
        handle=1,
        prompt_tokens=[1, 2, 3],
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
    )
    req_ctx.disagg.request_id = 500
    # 100: DISAGG_UNAVAILABLE when transfer_backend unset / disagg disabled.
    ok, code, _, _, _ = svc_mod.validate_disagg_request_bytes(
        req_ctx.SerializeToString(), caps_no_disagg.SerializeToString(), {}, 1000, 30000
    )
    assert not ok and code == int(pb.common_pb2.ERROR_CODE_DISAGG_UNAVAILABLE)

    # 101: PHASE_NOT_SUPPORTED when transfer_backend set but phase omitted.
    caps_ctx_only = _disagg_caps(require_hmac=False)
    del caps_ctx_only.disagg.phases[:]
    caps_ctx_only.disagg.phases.extend(
        [pb.common_pb2.PHASE_AGGREGATED, pb.common_pb2.PHASE_CONTEXT_ONLY]
    )
    req_gen = pb.request_pb2.Request(
        handle=2,
        prompt_tokens=[1, 2, 3],
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
    )
    ok, code, _, _, _ = svc_mod.validate_disagg_request_bytes(
        req_gen.SerializeToString(), caps_ctx_only.SerializeToString(), {}, 1000, 30000
    )
    assert not ok and code == int(pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED)

    caps = _disagg_caps(require_hmac=True, key_id=_GOLDEN_KEY_ID)
    # 102: HANDOFF_INVALID when generation request lacks handoff.
    ok, code, _, _, _ = svc_mod.validate_disagg_request_bytes(
        req_gen.SerializeToString(),
        caps.SerializeToString(),
        {_GOLDEN_KEY_ID: _GOLDEN_KEY},
        1000,
        30000,
    )
    assert not ok and code == int(pb.common_pb2.ERROR_CODE_HANDOFF_INVALID)

    # 103: UNSUPPORTED_IN_DISAGG for n > 1 in v1.
    req_n2 = pb.request_pb2.Request()
    req_n2.CopyFrom(req_ctx)
    req_n2.sampling.num_sequences = 2
    ok, code, _, _, _ = svc_mod.validate_disagg_request_bytes(
        req_n2.SerializeToString(),
        caps.SerializeToString(),
        {_GOLDEN_KEY_ID: _GOLDEN_KEY},
        1000,
        30000,
    )
    assert not ok and code == int(pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG)

    # 105: PEER_INCOMPATIBLE on mismatched transfer_backend.
    digest = svc_mod.compute_request_digest_v1_bytes(req_gen.SerializeToString())
    bad_backend_kv = pb.disagg_pb2.KvHandoff(
        disagg_request_id=700,
        ctx_instance_id="ctx-inst-0",
        ctx_endpoint="127.0.0.1:9000",
        transfer_backend="UCX",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[42],
        request_digest=digest,
        digest_version=1,
        expires_after_ms=30000,
        effective_max_tokens=pb.disagg_pb2.EffectiveMaxTokens(value=8),
    )
    req_gen_bad = pb.request_pb2.Request()
    req_gen_bad.CopyFrom(req_gen)
    req_gen_bad.disagg.request_id = 700
    req_gen_bad.disagg.schedule_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
    req_gen_bad.disagg.handoff.ParseFromString(
        svc_mod.sign_handoff_bytes(bad_backend_kv.SerializeToString(), _GOLDEN_KEY_ID, _GOLDEN_KEY)
    )
    ok, code, _, _, _ = svc_mod.validate_disagg_request_bytes(
        req_gen_bad.SerializeToString(),
        caps.SerializeToString(),
        {_GOLDEN_KEY_ID: _GOLDEN_KEY},
        1000,
        30000,
    )
    assert not ok and code == int(pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE)

    # 104: ALREADY_EXISTS via DisaggHandoffManager duplicate context id.
    mgr = DisaggHandoffManager(
        DisaggHandoffConfig(enabled=True, instance_id="ctx-inst-0"),
        service_mod=svc_mod,
    )
    ok1, c1, _ = mgr.record_accepted(
        int(pb.common_pb2.PHASE_CONTEXT_ONLY), session_id=1, handle=1, disagg_request_id=888
    )
    ok2, c2, _ = mgr.record_accepted(
        int(pb.common_pb2.PHASE_CONTEXT_ONLY), session_id=1, handle=2, disagg_request_id=888
    )
    assert ok1 and c1 == 0
    assert not ok2 and c2 == int(pb.common_pb2.ERROR_CODE_ALREADY_EXISTS)

    # 106..109: runtime post-admission error classification.
    assert svc_mod.classify_disagg_runtime_error("handoff not found or expired") == int(
        pb.common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND
    )
    assert svc_mod.classify_disagg_runtime_error("peer unreachable: connection refused") == int(
        pb.common_pb2.ERROR_CODE_PEER_UNREACHABLE
    )
    assert svc_mod.classify_disagg_runtime_error("kv transfer failed on NIXL channel") == int(
        pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED
    )
    assert svc_mod.classify_disagg_runtime_error("kv transfer timed out after 5000ms") == int(
        pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT
    )


def test_release_handoffs_state_machine_and_tombstone(svc_mod: ModuleType) -> None:
    """ReleaseHandoffs enforces ctx_instance_id and covers RELEASED, NOT_FOUND, IN_TRANSFER, PENDING_CANCELLED."""
    mgr = DisaggHandoffManager(
        DisaggHandoffConfig(enabled=True, instance_id="ctx-A", handoff_ttl_ms=5000),
        service_mod=svc_mod,
    )
    # Prepare 3 handoffs in different states: 10=pending_context, 20=created, 30=in_transfer.
    assert mgr.record_accepted(
        int(pb.common_pb2.PHASE_CONTEXT_ONLY), session_id=1, handle=1, disagg_request_id=10
    )[0]
    assert mgr.record_accepted(
        int(pb.common_pb2.PHASE_CONTEXT_ONLY), session_id=1, handle=2, disagg_request_id=20
    )[0]
    assert mgr.mark_context_done(1, 2, 20)
    assert mgr.record_accepted(
        int(pb.common_pb2.PHASE_CONTEXT_ONLY), session_id=1, handle=3, disagg_request_id=30
    )[0]
    assert mgr.mark_context_done(1, 3, 30)
    assert mgr.mark_in_transfer(30)

    # Wrong ctx_instance_id fails whole batch with INVALID_ARGUMENT (3) without mutating state.
    bad_req = pb.control_pb2.ReleaseHandoffsRequest(
        items=[pb.disagg_pb2.HandoffKey(ctx_instance_id="wrong-inst", disagg_request_id=20)]
    )
    st_bad, _msg, _ = mgr.release_handoffs(bad_req)
    assert st_bad == 3
    assert mgr.active_handoffs_count() == 2

    cancelled: list[tuple[int, int]] = []
    released_kv: list[int] = []
    rel_req = pb.control_pb2.ReleaseHandoffsRequest(
        items=[
            pb.disagg_pb2.HandoffKey(ctx_instance_id="ctx-A", disagg_request_id=10),
            pb.disagg_pb2.HandoffKey(ctx_instance_id="ctx-A", disagg_request_id=20),
            pb.disagg_pb2.HandoffKey(ctx_instance_id="ctx-A", disagg_request_id=30),
            pb.disagg_pb2.HandoffKey(ctx_instance_id="ctx-A", disagg_request_id=999),
        ]
    )
    st, _, resp = mgr.release_handoffs(
        rel_req,
        cancel_fn=lambda s, h: cancelled.append((s, h)),
        release_kv_fn=lambda did, *, client_id=None: released_kv.append(did),
    )
    assert st == 0
    statuses = [r.status for r in resp.results]
    assert statuses == [
        pb.control_pb2.RELEASE_HANDOFF_STATUS_PENDING_CANCELLED,
        pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED,
        pb.control_pb2.RELEASE_HANDOFF_STATUS_IN_TRANSFER,
        pb.control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND,
    ]
    assert cancelled == [(1, 1)]
    assert released_kv == [20]
    # Tombstone suppresses CONTEXT_DONE for id=10.
    assert not mgr.mark_context_done(1, 1, 10)
    # Completing transfer for id=30 honors deferred release without interrupting earlier.
    mgr.mark_transfer_done(
        30,
        success=True,
        release_kv_fn=lambda did, *, client_id=None: released_kv.append(did),
    )
    assert released_kv == [20, 30]
    assert mgr.active_handoffs_count() == 0

    load = mgr.to_load_info_proto()
    assert load.released_handoffs == 2
    assert load.pending_cancelled_handoffs == 1


def test_three_point_decoupling_reclaims_only_undelivered_handoffs_on_disconnect(
    svc_mod: ModuleType,
) -> None:
    """Disconnect reclaims undelivered CONTEXT_DONE handoffs while keeping delivered ones alive."""
    mgr = DisaggHandoffManager(
        DisaggHandoffConfig(enabled=True, instance_id="ctx-0", handoff_ttl_ms=30000),
        service_mod=svc_mod,
    )
    # Handoff 100 (handle 1): CONTEXT_DONE delivered & acked before disconnect.
    # Handoff 200 (handle 2): CONTEXT_DONE still unacked in outbox at disconnect.
    mgr.record_accepted(
        int(pb.common_pb2.PHASE_CONTEXT_ONLY), session_id=7, handle=1, disagg_request_id=100
    )
    mgr.mark_context_done(7, 1, 100)
    mgr.record_accepted(
        int(pb.common_pb2.PHASE_CONTEXT_ONLY), session_id=7, handle=2, disagg_request_id=200
    )
    mgr.mark_context_done(7, 2, 200)
    assert mgr.active_handoffs_count() == 2

    reclaimed_ids: list[int] = []
    n = mgr.reclaim_undelivered_on_disconnect(
        7,
        undelivered_done_handles=[2],
        release_kv_fn=lambda did, *, client_id=None: reclaimed_ids.append(did),
    )
    assert n == 1
    assert reclaimed_ids == [200]
    assert mgr.active_handoffs_count() == 1
    load = mgr.to_load_info_proto()
    assert load.released_undelivered_handoffs == 1
    assert load.active_handoffs == 1


@pytest.mark.asyncio
async def test_live_grpc_context_done_to_generation_only_roundtrip(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Live 1-hop gRPC roundtrip: CONTEXT_ONLY -> SignedHandoff -> GENERATION_ONLY + ReleaseHandoffs."""
    rm, sm = native_mods
    worker = _FakeDisaggWorker()
    caps = _disagg_caps(require_hmac=True, key_id=_GOLDEN_KEY_ID)
    disagg_cfg = DisaggHandoffConfig(
        enabled=True,
        instance_id="ctx-inst-0",
        transfer_backend="NIXL",
        ctx_endpoint="127.0.0.1:9911",
        hmac_keys={_GOLDEN_KEY_ID: _GOLDEN_KEY},
        signing_key_id=_GOLDEN_KEY_ID,
        handoff_ttl_ms=30000,
    )
    cfg = DirectGrpcServerConfig(endpoint="127.0.0.1:0", disagg_config=disagg_cfg)
    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, worker),
        config=cfg,
        capabilities=caps,
        ring_module=rm,
        service_module=sm,
    )
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            sess_stub = grpc_stubs.SessionServiceStub(ch)
            ctrl_stub = grpc_stubs.ControlServiceStub(ch)
            stream = cast(_AsyncBidiStream, sess_stub.Stream())
            await stream.write(
                pb.session_pb2.ClientMessage(
                    open=pb.session_pb2.SessionOpen(
                        version=pb.common_pb2.ProtocolVersion(major=1, minor=3),
                        frontend_label="disagg-e2e",
                    )
                )
            )
            acc = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert acc.WhichOneof("payload") == "accepted"

            # 1. Submit CONTEXT_ONLY request and receive CONTEXT_DONE with SignedHandoff.
            ctx_req = pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[10, 20, 30],
                streaming=True,
                phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                stop=pb.request_pb2.StopParams(end_id=2, max_tokens=8),
            )
            ctx_req.disagg.request_id = 4242
            ctx_req.disagg.schedule_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(requests=[ctx_req])
                )
            )
            signed_handoff: pb.disagg_pb2.SignedHandoff | None = None
            frame_seq = 0
            for _ in range(8):
                msg = await asyncio.wait_for(stream.read(), timeout=5.0)
                if msg.WhichOneof("payload") == "frame":
                    frame_seq = int(msg.frame.frame_seq)
                    for row in wire_codec.decode_frame(msg.frame):
                        if row.handle == 1 and row.finish == int(
                            pb.common_pb2.FINISH_REASON_CONTEXT_DONE
                        ):
                            assert isinstance(row.extra, pb.output_pb2.RowExtra)
                            signed_handoff = row.extra.handoff
                            break
                    if signed_handoff is not None:
                        break
            assert signed_handoff is not None
            assert len(signed_handoff.mac) == 32
            assert signed_handoff.key_id == _GOLDEN_KEY_ID

            # 2. Forward the SignedHandoff verbatim in a GENERATION_ONLY request.
            gen_req = pb.request_pb2.Request(
                handle=2,
                prompt_tokens=[10, 20, 30],
                streaming=True,
                phase=pb.common_pb2.PHASE_GENERATION_ONLY,
                stop=pb.request_pb2.StopParams(end_id=2, max_tokens=8),
            )
            gen_req.disagg.request_id = 4242
            gen_req.disagg.schedule_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
            gen_req.disagg.handoff.CopyFrom(signed_handoff)
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(
                        requests=[gen_req], consumed_frame_seq=frame_seq
                    )
                )
            )
            gen_tokens: list[int] = []
            for _ in range(8):
                msg = await asyncio.wait_for(stream.read(), timeout=5.0)
                kind = msg.WhichOneof("payload")
                if kind == "submit_ack":
                    assert not msg.submit_ack.rejected, msg.submit_ack.rejected
                elif kind == "frame":
                    for row in wire_codec.decode_frame(msg.frame):
                        if row.handle == 2:
                            gen_tokens.extend(int(t) for t in row.tokens)
                    if gen_tokens:
                        break
            assert gen_tokens == [42, 43]

            # 3. ReleaseHandoffs over live ControlService RPC releases handoff 4242.
            rel_resp = await asyncio.wait_for(
                ctrl_stub.ReleaseHandoffs(
                    pb.control_pb2.ReleaseHandoffsRequest(
                        items=[
                            pb.disagg_pb2.HandoffKey(
                                ctx_instance_id="ctx-inst-0", disagg_request_id=4242
                            )
                        ]
                    )
                ),
                timeout=5.0,
            )
            assert len(rel_resp.results) == 1
            assert rel_resp.results[0].status == pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED
            assert 4242 in worker.released_handoffs

            # 4. GetLoad reflects DisaggLoadInfo counters.
            srv.runtime.publish_metrics_once()
            load_resp = await asyncio.wait_for(
                ctrl_stub.GetLoad(pb.control_pb2.GetLoadRequest()), timeout=5.0
            )
            assert load_resp.disagg.accepted_context_only == 1
            assert load_resp.disagg.accepted_generation_only == 1
            assert load_resp.disagg.context_done_emitted == 1
            assert load_resp.disagg.released_handoffs == 1

            stream.cancel()
    finally:
        srv.stop(grace_ms=500)


def test_disagg_security_dp_rank_fail_closed_and_mapper_fields(svc_mod: ModuleType) -> None:
    """Cover GENERATION_FIRST ctx_dp_rank check, HMAC fail-closed, key rotation, and benchmark_gen_only."""
    # 1. GENERATION_FIRST ctx_dp_rank mismatch with signed RendezvousTicket is rejected.
    ticket = pb.disagg_pb2.RendezvousTicket(
        ctx_instance_id="ctx-0",
        transfer_backend="NIXL",
        endpoint="127.0.0.1:9000",
        attention_dp_rank=2,
        issued_at_unix_ms=1000,
        ttl_ms=60000,
    )
    signed_ticket = pb.disagg_pb2.RendezvousTicket()
    signed_ticket.ParseFromString(
        svc_mod.sign_rendezvous_ticket_bytes(
            ticket.SerializeToString(), _GOLDEN_KEY_ID, _GOLDEN_KEY
        )
    )
    kv_gf = pb.disagg_pb2.KvHandoff(
        disagg_request_id=77,
        ctx_instance_id="ctx-0",
        ctx_endpoint="127.0.0.1:9000",
        transfer_backend="NIXL",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
        ctx_dp_rank=1,
        rendezvous_ticket=signed_ticket,
    )
    req_gf = pb.request_pb2.Request(
        handle=1,
        prompt_tokens=[1, 2, 3],
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        stop=pb.request_pb2.StopParams(end_id=2, max_tokens=4),
        disagg=pb.request_pb2.DisaggParams(
            request_id=77,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
            handoff=pb.disagg_pb2.SignedHandoff(handoff_bytes=kv_gf.SerializeToString()),
        ),
    )
    caps_gf = _disagg_caps(require_hmac=True, key_id=_GOLDEN_KEY_ID)
    caps_gf.disagg.schedule_styles.append(pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST)
    ok, code, _, _, _ = svc_mod.validate_disagg_request_bytes(
        req_gf.SerializeToString(),
        caps_gf.SerializeToString(),
        {_GOLDEN_KEY_ID: _GOLDEN_KEY},
        2000,
        30000,
    )
    assert not ok and code == int(pb.common_pb2.ERROR_CODE_HANDOFF_INVALID)

    # 2. HMAC fail-closed when keys configured even if capabilities scheme is NONE.
    caps_none = _disagg_caps(require_hmac=False)
    req_unsigned = pb.request_pb2.Request()
    req_unsigned.CopyFrom(req_gf)
    req_unsigned.disagg.schedule_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
    ok_u, code_u, _, _, _ = svc_mod.validate_disagg_request_bytes(
        req_unsigned.SerializeToString(),
        caps_none.SerializeToString(),
        {_GOLDEN_KEY_ID: _GOLDEN_KEY},
        2000,
        30000,
    )
    assert not ok_u and code_u == int(pb.common_pb2.ERROR_CODE_HANDOFF_INVALID)

    # 3. benchmark_gen_only (no handoff) maps cleanly + queue_age_us / prefill_usage pass through.
    req_bench = pb.request_pb2.Request(
        handle=2,
        prompt_tokens=[1, 2, 3],
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        queue_age_us=250_000,
        stop=pb.request_pb2.StopParams(end_id=2, max_tokens=4),
        disagg=pb.request_pb2.DisaggParams(
            request_id=99,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        ),
    )
    mapped_bench = map_request_proto(req_bench, allow_disagg=True)
    dp = mapped_bench.generation_request.disaggregated_params
    assert dp is not None and dp.request_type == "generation_only"
    assert dp.orig_elapsed_s == pytest.approx(0.25)

    # 4. DisaggHandoffConfig fails fast on empty instance_id when enabled,
    #    and DisaggHandoffManager supports key rotation via update_hmac_keys.
    with pytest.raises(ValueError):
        DisaggHandoffConfig(enabled=True, instance_id="")

    mgr_rot = DisaggHandoffManager(
        DisaggHandoffConfig(
            enabled=True,
            instance_id="ctx-rot",
            hmac_keys={"k1": b"\x01" * 32},
            signing_key_id="k1",
            require_hmac=True,
        ),
        service_mod=svc_mod,
    )
    mgr_rot.update_hmac_keys({"k2": b"\x02" * 32})
    signed_extra = mgr_rot.build_context_done_row_extra(
        pb.disagg_pb2.KvHandoff(disagg_request_id=12, ctx_instance_id="ctx-rot")
    )
    assert signed_extra.handoff.key_id == "k2" and len(signed_extra.handoff.mac) == 32


def test_disagg_beam_width_array_enforcement_and_tombstone_kv_release(
    ring_mod: ModuleType, svc_mod: ModuleType
) -> None:
    """beam_width_array must obey max_beam_width/logprobs caps, and tombstoned CONTEXT_DONE releases KV."""
    caps = _disagg_caps(require_hmac=False)
    caps.disagg.max_beam_width = 1
    req_arr = pb.request_pb2.Request(
        handle=7,
        prompt_tokens=[1, 2],
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        sampling=pb.request_pb2.SamplingParams(beam_width_array=[1, 4]),
        stop=pb.request_pb2.StopParams(end_id=2, max_tokens=1),
        disagg=pb.request_pb2.DisaggParams(
            request_id=701,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        ),
    )
    ok_arr, code_arr, _scope_arr, field_arr, _ = svc_mod.validate_disagg_request_bytes(
        req_arr.SerializeToString(), caps.SerializeToString(), {}, 2000, 30000
    )
    assert not ok_arr and code_arr == int(pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG)
    assert field_arr == "sampling.beam_width"

    # GENERATION_FIRST with beam_width_array=[1, 4] must also enforce gen_first_first_token_logprobs.
    caps_gf = _disagg_caps(require_hmac=False)
    caps_gf.disagg.max_beam_width = 4
    caps_gf.disagg.gen_first_first_token_logprobs = False
    kv_gf = pb.disagg_pb2.KvHandoff(
        disagg_request_id=702,
        ctx_instance_id="ctx-01",
        transfer_backend="NIXL",
        ctx_endpoint="127.0.0.1:9000",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
        rendezvous_ticket=pb.disagg_pb2.RendezvousTicket(
            ctx_instance_id="ctx-01",
            transfer_backend="NIXL",
            endpoint="127.0.0.1:9000",
            issued_at_unix_ms=1000,
            ttl_ms=60000,
        ),
    )
    req_gf_arr = pb.request_pb2.Request(
        handle=8,
        prompt_tokens=[1, 2],
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        sampling=pb.request_pb2.SamplingParams(beam_width_array=[1, 4]),
        stop=pb.request_pb2.StopParams(end_id=2, max_tokens=2),
        disagg=pb.request_pb2.DisaggParams(
            request_id=702,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
            handoff=pb.disagg_pb2.SignedHandoff(handoff_bytes=kv_gf.SerializeToString()),
        ),
    )
    ok_gf, code_gf, _scope_gf, field_gf, _ = svc_mod.validate_disagg_request_bytes(
        req_gf_arr.SerializeToString(), caps_gf.SerializeToString(), {}, 2000, 30000
    )
    assert not ok_gf and code_gf == int(pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG)
    assert field_gf == "sampling.beam_width"

    # Tombstoned context completion must still invoke engine KV release when CONTEXT_DONE is suppressed.
    released_cids: list[int] = []

    class _EngineWithCancel:
        def _cancel_context_transfer(self, cid: int) -> None:
            released_cids.append(cid)

    class _WorkerWithEngine:
        engine = _EngineWithCancel()

    class _NoopServer:
        def notify_session_egress(self, session_id: int) -> None:
            _ = session_id

        def close_session_slow_consumer(self, session_id: int, reason: str) -> None:
            _ = (session_id, reason)

    mgr = DisaggHandoffManager(
        DisaggHandoffConfig(enabled=True, instance_id="ctx-tomb", transfer_backend="NIXL"),
        service_mod=svc_mod,
    )
    accepted, _, _ = mgr.record_accepted(
        int(pb.common_pb2.PHASE_CONTEXT_ONLY),
        session_id=1,
        handle=7,
        disagg_request_id=701,
        client_id=9001,
    )
    assert accepted
    mgr.release_handoffs(
        pb.control_pb2.ReleaseHandoffsRequest(
            items=[pb.disagg_pb2.HandoffKey(ctx_instance_id="ctx-tomb", disagg_request_id=701)]
        )
    )
    outbox = ring_mod.SessionOutbox(16, 1024 * 1024, 2 * 1024 * 1024)
    sink = DirectSessionSink(
        1,
        outbox,
        ring_mod,
        _NoopServer(),
        disagg_manager=mgr,
        worker=cast(BaseWorker, _WorkerWithEngine()),
    )
    meta = RequestMappingMeta(
        handle=7,
        prompt_len=2,
        streaming=True,
        is_beam=False,
        num_sequences=1,
        requested_max_tokens=1,
        want_logprobs=False,
        want_cum_logprob=False,
        phase=int(pb.common_pb2.PHASE_CONTEXT_ONLY),
        disagg_request_id=701,
    )
    sink.register_request(meta, GenerationRequest([1, 2], SamplingParams(max_tokens=1)))
    item = DirectResponseItem(
        stream_id="session-1",
        handle=7,
        client_id=9001,
        is_final=True,
        token_ids=((42,),),
        finish_reasons=(tllm.FinishReason.NOT_FINISHED,),
        raw_response=_make_llm_response(
            9001, [42], is_final=True, finish_reason=tllm.FinishReason.NOT_FINISHED
        ),
    )
    assert sink.try_push_batch([item]) is True
    assert released_cids == [9001]

    # Tombstoned completion without context_phase_params emits CANCELLED without releasing KV.
    assert mgr.record_accepted(
        int(pb.common_pb2.PHASE_CONTEXT_ONLY),
        session_id=1,
        handle=8,
        disagg_request_id=702,
        client_id=9002,
    )[0]
    mgr.release_handoffs(
        pb.control_pb2.ReleaseHandoffsRequest(
            items=[pb.disagg_pb2.HandoffKey(ctx_instance_id="ctx-tomb", disagg_request_id=702)]
        )
    )
    sink.register_request(_mk_meta(8, pb.common_pb2.PHASE_CONTEXT_ONLY, did=702))
    assert sink.try_push_batch([_mk_item(8, 9002, (42,), tllm.FinishReason.END_ID, None)]) is True
    assert released_cids == [9001]


def _mk_meta(
    handle: int, phase: int, *, did: int = 0, streaming: bool = True, want_lp: bool = False
) -> RequestMappingMeta:
    return RequestMappingMeta(
        handle=handle,
        prompt_len=2,
        streaming=streaming,
        is_beam=False,
        num_sequences=1,
        requested_max_tokens=4,
        want_logprobs=want_lp,
        want_cum_logprob=False,
        phase=int(phase),
        disagg_request_id=did,
    )


def _mk_item(
    handle: int,
    cid: int,
    toks: tuple[int, ...],
    fr: tllm.FinishReason,
    raw: object,
    *,
    is_final: bool = True,
    stream_id: str = "session-1",
) -> DirectResponseItem:
    return DirectResponseItem(
        stream_id=stream_id,
        handle=handle,
        client_id=cid,
        is_final=is_final,
        token_ids=(toks,),
        finish_reasons=(fr,),
        raw_response=raw,
    )


def _row_extra(row: wire_codec.FrameRow) -> pb.output_pb2.RowExtra:
    assert isinstance(row.extra, pb.output_pb2.RowExtra)
    return row.extra


def _drain_rows(svc_mod: ModuleType, outbox: object) -> dict[int, wire_codec.FrameRow]:
    cfg = svc_mod.CoalescerConfig()
    cfg.max_rows_per_frame, cfg.max_frame_bytes = 64, 1 << 20
    coal, rows = svc_mod.FrameCoalescer(cfg), {}
    while (msg := coal.build_next_message(outbox)).status == svc_mod.CoalesceStatus.MESSAGE_READY:
        srv_msg = pb.session_pb2.ServerMessage.FromString(msg.wire_bytes)
        if srv_msg.WhichOneof("payload") == "frame":
            rows.update({r.handle: r for r in wire_codec.decode_frame(srv_msg.frame)})
    return rows


def test_disagg_mapper_ids_benchmark_gen_only_and_first_token_logprobs() -> None:
    """Cover #2 auto/zero disagg_request_id, #9 benchmark_gen_only, #20 request_digest, #7 logprobs."""
    ctx_no_id = pb.request_pb2.Request(
        handle=1,
        prompt_tokens=[1, 2],
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        ),
    )
    m1, m2 = (
        map_request_proto(ctx_no_id, allow_disagg=True),
        map_request_proto(ctx_no_id, allow_disagg=True),
    )
    assert (
        m1.meta.disagg_request_id >= MIN_GLOBAL_ID
        and m1.meta.disagg_request_id != m2.meta.disagg_request_id
    )
    assert m1.generation_request.disaggregated_params is not None
    assert m1.generation_request.disaggregated_params.disagg_request_id == m1.meta.disagg_request_id

    ctx_gf0 = pb.request_pb2.Request(
        handle=2,
        prompt_tokens=[1, 2],
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=0, schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
        ),
    )
    with pytest.raises(ValueError, match="non-zero disagg.request_id"):
        map_request_proto(ctx_gf0, allow_disagg=True)

    bench_req = pb.request_pb2.Request(
        handle=3,
        prompt_tokens=[1, 2],
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        sampling=pb.request_pb2.SamplingParams(beam_width=2, beam_width_array=[1, 3]),
        disagg=pb.request_pb2.DisaggParams(
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        ),
    )
    dp_def = map_request_proto(bench_req, allow_disagg=True).generation_request.disaggregated_params
    dp_sm = map_request_proto(
        bench_req, allow_disagg=True, vocab_size=5
    ).generation_request.disaggregated_params
    assert dp_def is not None and dp_sm is not None
    assert (
        dp_def.ctx_request_id == 1
        and dp_def.disagg_request_id is None
        and dp_def.first_gen_tokens == [7, 7, 7]
    )
    assert dp_sm.first_gen_tokens == [0, 0, 0]

    m_dig = map_request_bytes(
        ctx_no_id.SerializeToString(), allow_disagg=True, request_digest=b"\xab" * 32
    )
    assert m_dig.meta.request_digest == b"\xab" * 32 and not hasattr(
        m_dig.meta, "raw_request_bytes"
    )

    out_of_topk = {42: Logprob(-3.0, 10), 7: Logprob(-0.125, 1), 8: Logprob(-0.25, 2)}
    single_unranked = {9: Logprob(-0.5, None)}
    dec = _decode_first_token_logprobs(
        encode_first_token_logprobs(
            [out_of_topk, single_unranked, {}, np.float32(-0.25)], [42, 9, 0, 11]
        )
    )
    assert dec[:3] == [out_of_topk, single_unranked, {}] and dec[3] == pytest.approx(-0.25)
    assert _decode_first_token_logprobs(encode_first_token_logprobs([out_of_topk], ())) == [
        out_of_topk
    ]
    for bad_val in (
        [[{42: Logprob(-0.5, 1)}]],
        [{42: Logprob(-0.5, 1), 9: Logprob(-1.0, None)}],
        [{42: Logprob(-0.5, 1), 9: Logprob(-1.0, 5)}],
    ):
        with pytest.raises(ValueError):
            encode_first_token_logprobs(bad_val, [42])
    for bad_t in ([True], ["bad"]):
        with pytest.raises(TypeError):
            encode_first_token_logprobs(bad_t, [42])


def test_disagg_handoff_config_validation_rotation_active_counter_and_digest(
    svc_mod: ModuleType,
) -> None:
    """Cover #8/#19/#35 config+rotation+repr, #20 request_digest validation, #21 O(1) active+tombstone."""
    s1, s2 = b"S" * 32, b"T" * 32
    for bad in (
        lambda: DisaggHandoffConfig(enabled=True, instance_id="   "),
        lambda: DisaggHandoffConfig(enabled=True, instance_id="ctx", transfer_backend=" "),
        lambda: DisaggHandoffConfig(enabled=True, instance_id="ctx", hmac_keys={"  ": s1}),
        lambda: DisaggHandoffConfig(enabled=True, instance_id="ctx", hmac_keys={"k1": b""}),
        lambda: DisaggHandoffConfig(
            enabled=True, instance_id="ctx", hmac_keys=cast(dict[str, bytes], {"k1": "bad"})
        ),
        lambda: DisaggHandoffConfig(
            enabled=True, instance_id="ctx", hmac_keys={"k1": s1}, signing_key_id="k2"
        ),
        lambda: DisaggHandoffConfig(enabled=True, instance_id="ctx", require_hmac=True),
    ):
        with pytest.raises(ValueError):
            bad()

    cfg = DisaggHandoffConfig(
        enabled=True,
        instance_id="ctx-val",
        hmac_keys={"k1": s1},
        signing_key_id="k1",
        require_hmac=True,
        handoff_ttl_ms=5000,
    )
    assert "SSSS" not in repr(cfg)
    mgr = DisaggHandoffManager(cfg, service_mod=svc_mod)
    mgr.update_hmac_keys({"k2": s2, "k1": s1})
    assert (
        mgr.hmac_key_ids() == ("k1", "k2")
        and mgr.build_signed_handoff(pb.disagg_pb2.KvHandoff(disagg_request_id=1)).key_id == "k1"
    )
    mgr.update_hmac_keys({"k2": s2, "k1": s1}, signing_key_id="k2")
    with pytest.raises(ValueError):
        mgr.update_hmac_keys({}, signing_key_id="missing")
    assert mgr.hmac_key_ids() == ("k2", "k1")

    with pytest.raises(ValueError, match="32 bytes"):
        mgr.build_signed_handoff(
            pb.disagg_pb2.KvHandoff(disagg_request_id=2), request_digest=b"short"
        )
    kv_e = pb.disagg_pb2.KvHandoff.FromString(
        mgr.build_signed_handoff(pb.disagg_pb2.KvHandoff(disagg_request_id=3)).handoff_bytes
    )
    kv_d = pb.disagg_pb2.KvHandoff.FromString(
        mgr.build_signed_handoff(
            pb.disagg_pb2.KvHandoff(disagg_request_id=4), request_digest=b"\xcd" * 32
        ).handoff_bytes
    )
    assert (
        kv_e.request_digest == b""
        and kv_e.digest_version == 0
        and kv_d.request_digest == b"\xcd" * 32
        and kv_d.digest_version == 1
    )

    t0 = 100.0
    mgr.record_accepted(
        int(pb.common_pb2.PHASE_CONTEXT_ONLY),
        session_id=1,
        handle=1,
        disagg_request_id=50,
        now_mono=t0,
    )
    assert (
        mgr.active_handoffs_count() == 0
        and mgr.mark_context_done(1, 1, 50, now_mono=t0)
        and mgr.mark_context_done(1, 1, 50, now_mono=t0)
    )
    assert (
        mgr.active_handoffs_count() == 1
        and mgr.mark_in_transfer(50)
        and mgr.active_handoffs_count() == 1
    )
    mgr.mark_transfer_done(50, success=True)
    assert mgr.active_handoffs_count() == 0 and mgr.to_load_info_proto().active_handoffs == 0
    mgr.record_accepted(
        int(pb.common_pb2.PHASE_CONTEXT_ONLY),
        session_id=1,
        handle=2,
        disagg_request_id=51,
        now_mono=t0,
    )
    mgr.release_handoffs(
        pb.control_pb2.ReleaseHandoffsRequest(
            items=[pb.disagg_pb2.HandoffKey(ctx_instance_id="ctx-val", disagg_request_id=51)]
        ),
        now_mono=t0,
    )
    assert (
        mgr.check_context_tombstone(51, now_mono=t0 + 1.0) is True
        and mgr.check_context_tombstone(51, now_mono=t0 + 10.0) is False
    )
    assert (
        mgr.mark_context_done(1, 2, 51, now_mono=t0 + 10.0) is True
        and mgr.active_handoffs_count() == 1
    )


def test_disagg_context_early_stop_logprobs_remote_tail_and_partial_push(
    ring_mod: ModuleType, svc_mod: ModuleType
) -> None:
    """Cover #3 early-stop/no-cp/closed-outbox, #7 first_gen_logprobs+remote_tail, #11 partial push+coalescer."""
    released: list[int] = []
    notified: list[int] = []
    worker_d = SimpleNamespace(release_handoff=released.append)
    srv_d = SimpleNamespace(
        notify_session_egress=notified.append, close_session_slow_consumer=lambda _s, _r: None
    )
    mgr = DisaggHandoffManager(
        DisaggHandoffConfig(enabled=True, instance_id="ctx-c"), service_mod=svc_mod
    )
    outbox = ring_mod.SessionOutbox(32, 1 << 20, 2 << 20)
    sink = DirectSessionSink(
        1, outbox, ring_mod, srv_d, disagg_manager=mgr, worker=cast(BaseWorker, worker_d)
    )
    ctx_p, nf = int(pb.common_pb2.PHASE_CONTEXT_ONLY), tllm.FinishReason.NOT_FINISHED

    def _reg(s: DirectSessionSink, m: DisaggHandoffManager, sid: int, hdl: int, did: int) -> None:
        m.record_accepted(ctx_p, session_id=sid, handle=hdl, disagg_request_id=did)
        s.register_request(_mk_meta(hdl, ctx_p, did=did, want_lp=True))

    # #3: early-stop END_ID, STOP_WORDS, and cp=None clean pending_context and emit real tokens.
    for hdl, did, fr, has_cp in (
        (1, 101, tllm.FinishReason.END_ID, True),
        (2, 102, tllm.FinishReason.STOP_WORDS, True),
        (3, 103, nf, False),
    ):
        _reg(sink, mgr, 1, hdl, did)
        raw = _make_llm_response(500 + hdl, [99], finish_reason=fr, include_context_params=has_cp)
        assert sink.try_push_batch([_mk_item(hdl, 500 + hdl, (99,), fr, raw)])
    assert mgr.active_handoffs_count() == 0 and released == []
    er = _drain_rows(svc_mod, outbox)
    assert er[1].finish == int(pb.common_pb2.FINISH_REASON_END_ID) and er[1].tokens == [99]
    assert er[2].finish == int(pb.common_pb2.FINISH_REASON_STOP_SEQUENCE)
    assert er[3].finish == int(pb.common_pb2.FINISH_REASON_NOT_FINISHED)

    # #7: first_gen_logprobs (explicit, MTP fallback, bad omitted) + remote_tail_start=0.
    lp_map = {42: Logprob(-0.25, 1), 8: Logprob(-1.25, 2)}
    for hdl, did in ((4, 104), (5, 105), (6, 106), (7, 107)):
        _reg(sink, mgr, 1, hdl, did)
    assert sink.try_push_batch(
        [
            _mk_item(
                4,
                504,
                (42,),
                nf,
                _make_llm_response(504, [42], finish_reason=nf, first_gen_log_probs=[lp_map]),
            ),
            _mk_item(
                5,
                505,
                (42, 43),
                nf,
                _make_llm_response(505, [42, 43], finish_reason=nf, log_probs=[[-0.1, -0.3]]),
            ),
            _mk_item(
                6,
                506,
                (42,),
                nf,
                _make_llm_response(506, [42], finish_reason=nf, first_gen_log_probs=[[lp_map]]),
            ),
            _mk_item(
                7,
                507,
                (42,),
                nf,
                _make_llm_response(
                    507,
                    [42],
                    finish_reason=nf,
                    draft_tokens=[55],
                    first_gen_log_probs=[lp_map],
                    remote_tail_start=0,
                ),
            ),
        ]
    )
    lr = _drain_rows(svc_mod, outbox)
    kvs = {
        h: pb.disagg_pb2.KvHandoff.FromString(_row_extra(lr[h]).handoff.handoff_bytes)
        for h in (4, 5, 6, 7)
    }
    assert _decode_first_token_logprobs(kvs[4].first_gen_logprobs) == [lp_map]
    assert _decode_first_token_logprobs(kvs[5].first_gen_logprobs) == pytest.approx([-0.1, -0.3])
    assert len(kvs[6].first_gen_logprobs) == 0
    assert kvs[7].HasField("remote_tail_start") and kvs[7].remote_tail_start == 0
    assert not kvs[7].first_gen_tokens and not kvs[7].draft_tokens and not kvs[7].first_gen_logprobs

    # #11 intra-chunk partial push (1 of 2 rows committed) + #3 closed-outbox predicate.
    class _PartialOutbox:
        capacity, is_closed, calls = 8, False, 0

        def push_step_rows(self, rows: object, step_seq: int = 0) -> tuple[int, object]:
            _ = (rows, step_seq)
            self.calls += 1
            return (
                (1, ring_mod.PushStatus.FULL) if self.calls == 1 else (0, ring_mod.PushStatus.FULL)
            )

        def close(self) -> None:
            self.is_closed = True

    notified.clear()
    released.clear()
    mgr_p = DisaggHandoffManager(
        DisaggHandoffConfig(enabled=True, instance_id="ctx-p"), service_mod=svc_mod
    )
    sink_p = DirectSessionSink(
        2,
        _PartialOutbox(),
        ring_mod,
        srv_d,
        egress_ring_capacity=8,
        disagg_manager=mgr_p,
        worker=cast(BaseWorker, worker_d),
    )
    for hdl, did in ((10, 210), (11, 211)):
        _reg(sink_p, mgr_p, 2, hdl, did)
    assert not sink_p.try_push_batch(
        [
            _mk_item(
                10,
                610,
                (1,),
                nf,
                _make_llm_response(610, [1], finish_reason=nf),
                stream_id="session-2",
            ),
            _mk_item(
                11,
                611,
                (2,),
                nf,
                _make_llm_response(611, [2], finish_reason=nf),
                stream_id="session-2",
            ),
        ]
    )
    assert mgr_p.active_handoffs_count() == 1 and released == [211] and 2 in notified

    # Multi-beam PHASE_CONTEXT_ONLY emits exactly one CONTEXT_DONE row (not per-beam duplicates).
    outbox_b = ring_mod.SessionOutbox(16)
    mgr_b = DisaggHandoffManager(
        DisaggHandoffConfig(enabled=True, instance_id="ctx-b"), service_mod=svc_mod
    )
    sink_b = DirectSessionSink(
        3,
        outbox_b,
        ring_mod,
        srv_d,
        disagg_manager=mgr_b,
        worker=cast(BaseWorker, worker_d),
    )
    mgr_b.record_accepted(ctx_p, session_id=3, handle=20, disagg_request_id=220)
    sink_b.register_request(
        RequestMappingMeta(
            handle=20,
            prompt_len=4,
            streaming=True,
            is_beam=True,
            num_sequences=2,
            requested_max_tokens=16,
            want_logprobs=False,
            want_cum_logprob=False,
            stop_sequences=(),
            phase=ctx_p,
            disagg_request_id=220,
            schedule_style=int(pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST),
        )
    )
    # Beam 0 hit STOP_WORDS while beam 1 still needs handoff -> still emits one CONTEXT_DONE row.
    beam_item = DirectResponseItem(
        stream_id="session-3",
        handle=20,
        client_id=620,
        token_ids=((11,), (22,)),
        finish_reasons=(tllm.FinishReason.STOP_WORDS, nf),
        is_final=True,
        raw_response=_make_llm_response(620, [11, 22], finish_reason=nf),
    )
    assert sink_b.try_push_batch([beam_item])
    assert mgr_b.active_handoffs_count() == 1
    beam_rows = outbox_b.drain_egress(16)
    assert len(beam_rows) == 1 and beam_rows[0].finish_reason == int(
        pb.common_pb2.FINISH_REASON_CONTEXT_DONE
    )

    released.clear()
    for hdl, did in ((12, 212), (13, 213)):
        _reg(sink_p, mgr_p, 2, hdl, did)
    assert not sink_p.try_push_batch(
        [
            _mk_item(
                12,
                612,
                (1,),
                nf,
                _make_llm_response(612, [1], finish_reason=nf),
                stream_id="session-2",
            ),
            _mk_item(
                13,
                613,
                (2,),
                tllm.FinishReason.END_ID,
                _make_llm_response(613, [2], finish_reason=tllm.FinishReason.END_ID),
                stream_id="session-2",
            ),
        ]
    )
    assert released == [212]

    # #11: FrameCoalescer.collect_undelivered_done_handles excludes already-emitted mUnackedFrames.
    ob_c, ccfg = ring_mod.SessionOutbox(16, 1 << 16, 1 << 18), svc_mod.CoalescerConfig()
    ccfg.max_rows_per_frame, ccfg.max_frame_bytes = 1, 1 << 16
    coal, df, cd = (
        svc_mod.FrameCoalescer(ccfg),
        ring_mod.ROW_FLAG_FIRST_ROW | ring_mod.ROW_FLAG_SEQ_FINAL | ring_mod.ROW_FLAG_REQUEST_DONE,
        int(pb.common_pb2.FINISH_REASON_CONTEXT_DONE),
    )
    assert ob_c.push_step_rows(
        [
            ring_mod.StepRow(handle=1, tokens=[], finish_reason=cd, seq=0, row_flags=df),
            ring_mod.StepRow(handle=2, tokens=[], finish_reason=cd, seq=0, row_flags=df),
        ],
        step_seq=1,
    ) == (2, ring_mod.PushStatus.OK)
    emitted = coal.build_next_message(ob_c)
    assert emitted.status == svc_mod.CoalesceStatus.MESSAGE_READY and list(
        emitted.done_handles
    ) == [1]
    assert list(coal.collect_undelivered_done_handles(ob_c)) == [2]


def test_disagg_gen_watchdog_streaming_only_and_fatal_drain_retry_scopes(
    ring_mod: ModuleType, svc_mod: ModuleType
) -> None:
    """Cover #10 streaming-only gen_max_wait_ms watchdog + race guard, #20/#26 fatal-drain retry scopes."""
    outbox = ring_mod.SessionOutbox(32, 1 << 20, 2 << 20)
    taken_digests: list[tuple[int, int]] = []
    cancelled: list[tuple[str, int]] = []

    def _take_digest(sid: int, hdl: int) -> bytes:
        taken_digests.append((sid, hdl))
        return b"\xef" * 32

    stub_ring = SimpleNamespace(
        ingress_dequeue_pos=0, drain_ingress=lambda _n=256: [], close=lambda: None
    )
    stub_srv = SimpleNamespace(
        ingress_event_fd=-1,
        ring_bridge=lambda: stub_ring,
        poll_session_events=lambda: [],
        poll_cancel_events=lambda: [],
        get_session_outbox=lambda sid: outbox if sid == 1 else None,
        notify_session_egress=lambda _s: None,
        close_session_slow_consumer=lambda _s, _r="": None,
        enter_draining=lambda _m="": None,
        enter_dead=lambda _m="": None,
        update_kv_capacity_bytes=lambda _d: None,
        update_load_info_bytes=lambda _d: None,
        ack_ingress_event=lambda: None,
        take_request_digest=_take_digest,
    )
    stub_adapter = SimpleNamespace(
        pending_fatal_message=None,
        cancel=lambda s, h: cancelled.append((s, h)),
        has_live_entries=lambda: True,
        has_inflight_push=lambda: False,
    )
    worker = _FakeDisaggWorker()
    mgr = DisaggHandoffManager(
        DisaggHandoffConfig(enabled=True, instance_id="ctx-wd", gen_max_wait_ms=100),
        service_mod=svc_mod,
    )
    runtime = DirectRuntime(
        worker=cast(BaseWorker, worker),
        native_server=stub_srv,
        ring_mod=ring_mod,
        service_mod=svc_mod,
        adapter=cast(DirectWorkerAdapter, stub_adapter),
        disagg_manager=mgr,
    )
    sink = DirectSessionSink(1, outbox, ring_mod, stub_srv, disagg_manager=mgr, worker=worker)
    runtime._sinks[1] = sink

    for hdl, streaming in ((1, True), (2, False), (3, True)):
        sink.register_request(
            _mk_meta(hdl, pb.common_pb2.PHASE_GENERATION_ONLY, streaming=streaming), now_mono=10.0
        )
    assert sink.try_push_batch(
        [_mk_item(3, 303, (5,), tllm.FinishReason.NOT_FINISHED, None, is_final=False)]
    )
    assert (
        sink.push_direct_error(
            3, int(pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT), "late", require_unemitted_row=True
        )
        is False
    )
    assert runtime.check_gen_watchdogs(now_mono=10.2) == 1 and cancelled == [("session-1", 1)]
    load = mgr.to_load_info_proto()
    assert load.gen_watchdog_fired == 1 and load.failed_handoffs == 0
    wd_rows = _drain_rows(svc_mod, outbox)
    err1 = _row_extra(wd_rows[1]).error
    assert (
        err1.code == int(pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT)
        and err1.retry_scope == int(pb.common_pb2.RETRY_SCOPE_FROM_PREFILL)
        and 2 not in wd_rows
    )

    worker.engine = SimpleNamespace(_fatal_error="gpu-fault")
    drain_cases = (
        (
            10,
            pb.request_pb2.Request(
                handle=10, phase=pb.common_pb2.PHASE_AGGREGATED
            ).SerializeToString(),
            pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
        ),
        (
            11,
            pb.request_pb2.Request(
                handle=11, phase=pb.common_pb2.PHASE_CONTEXT_ONLY
            ).SerializeToString(),
            pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID,
        ),
        (
            12,
            pb.request_pb2.Request(
                handle=12, phase=pb.common_pb2.PHASE_GENERATION_ONLY
            ).SerializeToString(),
            pb.common_pb2.RETRY_SCOPE_FROM_PREFILL,
        ),
        (13, b"\xff\xff\xff", pb.common_pb2.RETRY_SCOPE_SAME_REQUEST),
    )
    for hdl, payload, _scope in drain_cases:
        runtime._handle_ingress_item(
            SimpleNamespace(
                kind=ring_mod.IngressKind.SUBMIT,
                session_id=1,
                handle=hdl,
                aux=0,
                prompt_tokens=(),
                payload=payload,
            )
        )
    drain_rows = _drain_rows(svc_mod, outbox)
    for hdl, _payload, expected_scope in drain_cases:
        err = _row_extra(drain_rows[hdl]).error
        assert (
            err.code == int(pb.common_pb2.ERROR_CODE_DRAINING)
            and err.retry_scope == int(expected_scope)
            and err.engine_fatal is False
        )
    assert (1, 11) in taken_digests and mgr.to_load_info_proto().accepted_context_only == 0


@pytest.mark.asyncio
async def test_disagg_cpp_validator_caps_release_gate_and_request_digest_take(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Cover #4/#37 C++ validator fixes, #5/#6/#24/#25 caps+ReleaseHandoffs gate, #20/#21 native hooks."""
    rm, sm = native_mods
    caps_all = _disagg_caps(require_hmac=False)
    caps_all.disagg.benchmark_gen_only = True
    caps_b = caps_all.SerializeToString()

    r_gf0 = pb.request_pb2.Request(
        handle=1,
        prompt_tokens=[1, 2],
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=0, schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
        ),
    )
    r_tail = pb.request_pb2.Request(
        handle=2,
        prompt_tokens=[1, 2],
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=9,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
            prompt_tail_omitted_tokens=2,
        ),
    )
    r_bench = pb.request_pb2.Request(
        handle=3,
        prompt_tokens=[1, 2],
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(),
    )
    assert sm.validate_disagg_request_bytes(r_gf0.SerializeToString(), caps_b, {}, 1000, 30000)[
        :2
    ] == (False, int(pb.common_pb2.ERROR_CODE_HANDOFF_INVALID))
    assert sm.validate_disagg_request_bytes(r_tail.SerializeToString(), caps_b, {}, 1000, 30000)[
        :2
    ] == (False, int(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT))
    assert (
        sm.validate_disagg_request_bytes(r_bench.SerializeToString(), caps_b, {}, 1000, 30000)[0]
        is True
    )

    r_op = pb.request_pb2.Request(
        handle=4,
        prompt_tokens=[1, 2],
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=44, schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        ),
    )
    kv_op = pb.disagg_pb2.KvHandoff(
        disagg_request_id=44,
        ctx_instance_id="ctx-0",
        transfer_backend="NIXL",
        opaque_state=b"op",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        request_digest=sm.compute_request_digest_v1_bytes(r_op.SerializeToString()),
        digest_version=1,
    )
    r_op.disagg.handoff.handoff_bytes = kv_op.SerializeToString()
    assert (
        sm.validate_disagg_request_bytes(r_op.SerializeToString(), caps_b, {}, 1000, 30000)[0]
        is True
    )
    kv_op.opaque_state = b""
    r_op.disagg.handoff.handoff_bytes = kv_op.SerializeToString()
    assert sm.validate_disagg_request_bytes(r_op.SerializeToString(), caps_b, {}, 1000, 30000)[
        :2
    ] == (False, int(pb.common_pb2.ERROR_CODE_HANDOFF_INVALID))
    assert sm.classify_disagg_runtime_error("kv cache transfer aborted") == int(
        pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED
    )

    # #24: PHASE_GENERATION_ONLY skips max_num_tokens prefill check when chunked_prefill=False.
    caps_ncp = _disagg_caps(require_hmac=False)
    caps_ncp.disagg.benchmark_gen_only = True
    caps_ncp.model.chunked_prefill = False
    caps_ncp.model.max_num_tokens = 4
    caps_ncp.model.max_seq_len = 256
    pv = sm.ProtocolValidator(caps_ncp.SerializeToString())
    long_prompt = [1] * 10
    batch_ncp = pb.session_pb2.SubmitBatch(
        requests=[
            pb.request_pb2.Request(
                handle=31,
                prompt_tokens=long_prompt,
                stop=pb.request_pb2.StopParams(end_id=2),
                phase=pb.common_pb2.PHASE_GENERATION_ONLY,
                disagg=pb.request_pb2.DisaggParams(),
            ),
            pb.request_pb2.Request(
                handle=32,
                prompt_tokens=long_prompt,
                stop=pb.request_pb2.StopParams(end_id=2),
                phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                disagg=pb.request_pb2.DisaggParams(
                    request_id=77, schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
                ),
            ),
        ]
    )
    acc_ncp, ack_ncp_b = pv.validate_submit_batch_detailed(
        batch_ncp.SerializeToString(), batch_seq=1, effective_minor=3
    )
    ack_ncp = pb.common_pb2.SubmitAck.FromString(ack_ncp_b)
    assert acc_ncp == [0] and len(ack_ncp.rejected) == 1
    assert ack_ncp.rejected[0].handle == 32 and ack_ncp.rejected[0].error.code == (
        pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG
    )

    disagg_cfg = DisaggHandoffConfig(
        enabled=True,
        instance_id="ctx-gate",
        hmac_keys={"k1": _GOLDEN_KEY},
        signing_key_id="k1",
        require_hmac=True,
    )
    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, _FakeDisaggWorker(supports_release=False)),
        config=DirectGrpcServerConfig(endpoint="127.0.0.1:0", disagg_config=disagg_cfg),
        ring_module=rm,
        service_module=sm,
    )
    take_digest_fn = getattr(srv.native_server, "take_request_digest", None)
    assert (
        not hasattr(srv.native_server, "set_active_handoffs_count")
        and callable(take_digest_fn)
        and take_digest_fn(999, 1) == b""
    )
    with pytest.raises(ValueError):
        srv.update_disagg_hmac_keys({}, signing_key_id="missing")
    assert srv.disagg_manager.hmac_key_ids() == ("k1",)
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            ctrl = grpc_stubs.ControlServiceStub(ch)
            dc = (
                await asyncio.wait_for(ctrl.GetInfo(pb.control_pb2.GetInfoRequest()), timeout=5.0)
            ).capabilities.disagg
            assert (
                list(dc.schedule_styles) == [pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST]
                and dc.supports_release is False
                and dc.remote_tail is False
            )
            with pytest.raises(grpc.aio.AioRpcError) as exc_rel:
                await asyncio.wait_for(
                    ctrl.ReleaseHandoffs(
                        pb.control_pb2.ReleaseHandoffsRequest(
                            items=[
                                pb.disagg_pb2.HandoffKey(
                                    ctx_instance_id="ctx-gate", disagg_request_id=1
                                )
                            ]
                        )
                    ),
                    timeout=5.0,
                )
            assert exc_rel.value.code() == grpc.StatusCode.UNIMPLEMENTED
    finally:
        srv.stop(grace_ms=500)

    for ctx_only, expected_rt in ((False, True), (True, False)):
        w_rt = _FakeDisaggWorker()
        w_rt.engine = SimpleNamespace(
            model_engine=SimpleNamespace(
                model=SimpleNamespace(
                    model=SimpleNamespace(
                        disagg_remote_tail_replay=True, disagg_context_only=ctx_only
                    )
                )
            )
        )
        srv_rt = DirectGrpcEngineServer(
            worker=cast(BaseWorker, w_rt),
            config=DirectGrpcServerConfig(
                endpoint="127.0.0.1:0",
                disagg_config=DisaggHandoffConfig(enabled=True, instance_id="ctx-rt"),
            ),
            ring_module=rm,
            service_module=sm,
        )
        assert srv_rt._caps.disagg.remote_tail is expected_rt

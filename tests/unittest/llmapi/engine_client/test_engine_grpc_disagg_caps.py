# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for gRPC disagg control, capability/peer validation, and FrameDecoder."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from http import HTTPStatus
from typing import cast

import grpc
import pytest
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.llmapi.engine_client.grpc import capabilities as cap_m
from tensorrt_llm.llmapi.engine_client.grpc import control as ctrl_m
from tensorrt_llm.llmapi.engine_client.grpc import errors as err_m
from tensorrt_llm.llmapi.engine_client.grpc import frame_decoder as fd_m

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]
_C, _CAP, _DP = pb.common_pb2, pb.capabilities_pb2, pb.request_pb2.DisaggParams
_CF, _GF = _C.SCHEDULE_STYLE_CONTEXT_FIRST, _C.SCHEDULE_STYLE_GENERATION_FIRST
_AGG, _CTX, _GEN = _C.PHASE_AGGREGATED, _C.PHASE_CONTEXT_ONLY, _C.PHASE_GENERATION_ONLY
_ServicerCtx = grpc.aio.ServicerContext[object, object]
_HandoffItems = Sequence[ProtoMessage | tuple[str, int]]


def _caps(
    phases: tuple[int, ...] = (_CTX,),
    tb: str = "nixl",
    styles: tuple[int, ...] = (_CF,),
    max_ho: int = 4096,
    d_qa: bool = True,
    keys: tuple[str, ...] = ("k1",),
    max_seq: int = 128,
    bench: bool = False,
) -> pb.capabilities_pb2.Capabilities:
    c = _CAP.Capabilities()
    c.model.name, c.model.architecture, c.model.vocab_size = "test-model", "TestModel", 100
    c.model.max_seq_len, c.model.max_num_tokens = max_seq, 16
    c.tokenizer.vocab_size, c.tokenizer.bos_token_id = 100, 1
    c.tokenizer.files_sha256 = b"\x11" * 32
    c.tokenizer.eos_token_ids.append(2)
    c.sampling.max_num_sequences, c.stop.min_tokens.kind = 4, _CAP.PARAM_DOMAIN_KIND_ANY
    c.sched.conversation_id = c.sched.queue_age = c.kv.cache_salt = True
    c.kv.tokens_per_block = 32
    d = c.disagg
    d.instance_id, d.transfer_backend = "ctx-0", tb
    d.supports_release, d.benchmark_gen_only = True, bench
    d.phases.extend(phases)
    d.schedule_styles.extend(styles)
    d.kv_layout.dtype, d.kv_layout.layout_fingerprint = _C.DTYPE_BF16, b"lyt-v1"
    d.max_beam_width = d.max_num_sequences = 1
    d.queue_age, d.max_handoff_bytes, d.uses_engine_state = d_qa, max_ho, True
    d.digest_versions.append(1)
    d.integrity.scheme = _CAP.INTEGRITY_SCHEME_HMAC_SHA256
    d.integrity.key_ids.extend(keys)
    return c


def _ho(*, mac: bool = True, es: bytes = b"\xaa" * 12) -> pb.disagg_pb2.SignedHandoff:
    kv = pb.disagg_pb2.KvHandoff(disagg_request_id=101, ctx_instance_id="ctx-0", engine_state=es)
    kv.transfer_backend, kv.schedule_style, kv.digest_version = "nixl", _CF, 1
    kv.first_gen_tokens.append(42)
    return wire_codec.sign_handoff(kv, key=(b"secret" if mac else None), key_id="k1")


def _req(
    phase: int = _AGG,
    disagg: pb.request_pb2.DisaggParams | None = None,
    *,
    prompt: tuple[int, ...] = (1, 2, 3),
    max_t: int | None = None,
    min_t: int | None = None,
    n: int = 1,
    beam: int = 1,
    qa: int | None = None,
) -> pb.request_pb2.Request:
    r = pb.request_pb2.Request(handle=1, prompt_tokens=prompt, phase=phase)
    r.stop.end_id = 2
    r.sampling.num_sequences, r.sampling.beam_width = n, beam
    if max_t is not None:
        r.stop.max_tokens = max_t
    if min_t is not None:
        r.stop.min_tokens = min_t
    if disagg is not None:
        r.disagg.CopyFrom(disagg)
    if qa is not None:
        r.queue_age_us = qa
    return r


def _bad(
    cache: cap_m.CapabilityCache, req: pb.request_pb2.Request, code: int, field: str | None = None
) -> None:
    with pytest.raises(err_m.EngineValidationError) as exc:
        cache.validate_request(req)
    assert exc.value.code == code and (field is None or exc.value.field == field)


def test_control_release_handoffs_and_disagg_load() -> None:
    async def _run() -> None:
        seen: list[tuple[str, int]] = []
        with_disagg = False

        class _Svc(grpc_stubs.ControlServiceServicer):
            async def ReleaseHandoffs(
                self, req: pb.control_pb2.ReleaseHandoffsRequest, ctx: _ServicerCtx
            ) -> ProtoMessage:
                del ctx
                res = []
                for idx, it in enumerate(req.items):
                    seen.append((it.ctx_instance_id, int(it.disagg_request_id)))
                    res.append(pb.control_pb2.ReleaseHandoffResult(key=it, status=(idx % 4) + 1))
                return pb.control_pb2.ReleaseHandoffsResponse(results=res)

            async def GetLoad(self, req: object, ctx: _ServicerCtx) -> ProtoMessage:
                del req, ctx
                load = pb.control_pb2.LoadInfo(running_requests=3, queued_requests=1)
                if with_disagg:
                    load.disagg.accepted_context_only, load.disagg.active_handoffs = 10, 2
                    load.disagg.released_handoffs = 4
                return load

        srv = grpc.aio.server()
        grpc_stubs.add_ControlServiceServicer_to_server(_Svc(), srv)
        port = srv.add_insecure_port("127.0.0.1:0")
        await srv.start()
        ch = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        cli = ctrl_m.ControlClient(ch, timeout=5.0)
        try:
            k_msg = pb.disagg_pb2.HandoffKey(ctx_instance_id="ctx-0", disagg_request_id=102)
            r1 = await cli.release_handoffs([("ctx-0", 101), k_msg])
            r2 = await cli.release_handoffs(
                ctx_instance_id="c1", disagg_request_ids=[0, (1 << 64) - 1]
            )
            assert [int(x.status) for x in r1.results] == [1, 2]
            assert [int(x.status) for x in r2.results] == [1, 2]
            assert seen == [("ctx-0", 101), ("ctx-0", 102), ("c1", 0), ("c1", (1 << 64) - 1)]

            agg = await cli.get_load()
            assert ctrl_m.parse_disagg_load_info(None) is None
            assert await cli.get_disagg_load() is None
            assert ctrl_m.parse_disagg_load_info(agg) is None
            assert "disaggLoadStats" not in ctrl_m.load_info_proto_to_iteration_stat(agg)

            with_disagg = True
            d_load = await cli.get_load()
            assert isinstance(d_load, pb.control_pb2.LoadInfo)
            exp = ctrl_m.DisaggLoadSnapshot(
                accepted_context_only=10, active_handoffs=2, released_handoffs=4
            )
            assert await cli.get_disagg_load() == exp
            assert ctrl_m.parse_disagg_load_info(d_load.disagg) == exp
            dstat = ctrl_m.load_info_proto_to_iteration_stat(d_load)["disaggLoadStats"]
            assert isinstance(dstat, dict) and dstat["active_handoffs"] == 2
            with pytest.raises(TypeError):
                ctrl_m.parse_disagg_load_info(pb.control_pb2.GetLoadRequest())

            bad_items: list[object] = [[], [("", 1)], [("c", -1)], [("c", True)], [("c", 1 << 64)]]
            bad_items.extend(([("c",)], "c", [pb.control_pb2.GetLoadRequest()]))
            for item in bad_items:
                with pytest.raises((ValueError, TypeError)):
                    await cli.release_handoffs(cast("_HandoffItems", item))
            bad_calls: tuple[Callable[[], Awaitable[object]], ...] = (
                lambda: cli.release_handoffs(),
                lambda: cli.release_handoffs(ctx_instance_id="c"),
                lambda: cli.release_handoffs(disagg_request_ids=[1]),
                lambda: cli.release_handoffs(ctx_instance_id=" ", disagg_request_ids=[1]),
                lambda: cli.release_handoffs([("c", 1)], ctx_instance_id="c"),
            )
            for call in bad_calls:
                with pytest.raises((ValueError, TypeError)):
                    await call()
        finally:
            await ch.close()
            await srv.stop(grace=0)

    asyncio.run(_run())


def test_capability_properties_and_disagg_request_validation() -> None:
    em = cap_m.CapabilityCache()
    props = (
        "supports_disagg disagg_instance_id disagg_phases disagg_transfer_backend "
        "disagg_schedule_styles supports_disagg_release disagg_max_handoff_bytes "
        "supports_disagg_queue_age supports_queue_age supports_conversation_id supports_cache_salt"
    ).split()
    assert not any(getattr(em, a) for a in props)

    agg = cap_m.CapabilityCache(_caps((_AGG,), tb=""))
    agg.validate_request(_req(_AGG))
    _bad(agg, _req(_AGG, _DP()), _C.ERROR_CODE_UNSUPPORTED, "disagg")
    _bad(agg, _req(_CTX, _DP()), _C.ERROR_CODE_PHASE_NOT_SUPPORTED, "phase")
    _bad(agg, _req(_GEN, _DP()), _C.ERROR_CODE_PHASE_NOT_SUPPORTED, "phase")

    cf = _DP(schedule_style=_CF)
    no_tb = cap_m.CapabilityCache(_caps((_CTX,), tb=""))
    assert not no_tb.supports_disagg
    _bad(no_tb, _req(_CTX, cf), _C.ERROR_CODE_DISAGG_UNAVAILABLE, "phase")

    pc = cap_m.CapabilityCache(_caps(styles=(_CF, _GF)))
    assert all(getattr(pc, a) for a in props) and pc.disagg_instance_id == "ctx-0"
    assert pc.disagg_phases == frozenset({_CTX}) and pc.disagg_transfer_backend == "nixl"
    assert pc.disagg_schedule_styles == frozenset({_CF, _GF})
    assert pc.disagg_max_handoff_bytes == 4096

    pc.validate_request(_req(_CTX, cf, min_t=10))
    pc.validate_request(_req(_CTX, cf, min_t=10, max_t=128, qa=500))
    ho, inv, da = _ho(), _C.ERROR_CODE_INVALID_ARGUMENT, _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG
    _bad(pc, _req(_AGG), _C.ERROR_CODE_PHASE_NOT_SUPPORTED, "phase")
    _bad(pc, _req(_CTX), inv, "disagg")
    _bad(pc, _req(_CTX, cf, min_t=10, max_t=4), inv, "stop.min_tokens")
    _bad(pc, _req(_CTX, _DP(schedule_style=_CF, handoff=ho)), inv, "disagg.handoff")
    _bad(pc, _req(_CTX, _DP()), inv, "disagg.schedule_style")
    _bad(pc, _req(_CTX, _DP(schedule_style=_GF)), inv, "disagg.request_id")
    _bad(pc, _req(_CTX, _DP(schedule_style=_CF, prompt_tail_omitted_tokens=2)), inv)
    _bad(pc, _req(_CTX, cf, n=2), da, "sampling.num_sequences")
    _bad(pc, _req(_CTX, cf, beam=2), da, "sampling.beam_width")

    no_dqa = cap_m.CapabilityCache(_caps((_AGG, _CTX), d_qa=False))
    no_dqa.validate_request(_req(_AGG, qa=10))
    _bad(no_dqa, _req(_CTX, cf, qa=10), da, "queue_age_us")

    dc = cap_m.CapabilityCache(_caps((_GEN,), max_ho=256))
    dc.validate_request(_req(_GEN, _DP(schedule_style=_CF, handoff=ho), prompt=tuple(range(20))))
    _bad(dc, _req(_GEN, _DP()), _C.ERROR_CODE_HANDOFF_INVALID, "disagg.handoff")
    _bad(dc, _req(_GEN, _DP(handoff=pb.disagg_pb2.SignedHandoff())), _C.ERROR_CODE_HANDOFF_INVALID)
    _bad(dc, _req(_GEN, _DP(handoff=_ho(es=b"\xbb" * 300))), da, "disagg.handoff")
    _bad(dc, _req(_GEN, _DP(schedule_style=_GF, handoff=ho)), da, "disagg.schedule_style")
    tail_req = _req(_GEN, _DP(handoff=ho, prompt_tail_omitted_tokens=126))
    _bad(dc, tail_req, _C.ERROR_CODE_CONTEXT_TOO_LONG)
    dc_gf = cap_m.CapabilityCache(_caps((_GEN,), styles=(_CF, _GF)))
    _bad(dc_gf, _req(_GEN, _DP(schedule_style=_GF, handoff=ho), qa=10), inv, "queue_age_us")
    cap_m.CapabilityCache(_caps((_GEN,), bench=True)).validate_request(_req(_GEN, _DP()))


def test_role_reconnect_and_pd_peer_validation() -> None:
    p = _caps((_CTX,), keys=("k2", "k1"))
    d = _caps((_GEN,), keys=("k1", "k2"), max_seq=256, max_ho=8192)
    cap_m.CapabilityCache(p).validate_server_role("context")
    cap_m.validate_server_role(d, "GENERATION")
    cap_m.validate_server_role(_CAP.Capabilities(), "aggregated")

    def _peer_err(call: Callable[[], None]) -> None:
        with pytest.raises(err_m.EngineRequestError) as exc:
            call()
        assert exc.value.code == _C.ERROR_CODE_PEER_INCOMPATIBLE
        assert exc.value.http_status == HTTPStatus.INTERNAL_SERVER_ERROR

    with pytest.raises(err_m.EngineValidationError) as e_arg:
        cap_m.validate_server_role(p, "bogus")
    assert e_arg.value.code == _C.ERROR_CODE_INVALID_ARGUMENT
    for bc, role in ((p, "generation"), (_caps(tb=""), "context"), (p, "aggregated")):
        _peer_err(partial(cap_m.validate_server_role, bc, role))

    re_p = _caps(keys=("k2", "k3"), max_ho=8192)
    cap_m.validate_reconnect_compatibility(p, re_p, expected_role="context")
    cap_m.validate_pd_peer_pair(cap_m.CapabilityCache(p), cap_m.CapabilityCache(d))

    def _mut(base: pb.capabilities_pb2.Capabilities, path: str, val: object) -> ProtoMessage:
        out = _CAP.Capabilities()
        out.CopyFrom(base)
        *parents, leaf = path.split(".")
        tgt: object = out
        for part in parents:
            tgt = getattr(tgt, part)
        if isinstance(val, list):
            getattr(tgt, leaf)[:] = val
        else:
            setattr(tgt, leaf, val)
        return out

    common: list[tuple[str, object]] = [("model.name", "x"), ("model.architecture", "X")]
    common += [("model.vocab_size", 200), ("model.is_encoder_decoder", True)]
    common += [("model.max_seq_len", 64), ("tokenizer.files_sha256", b"\x22" * 32)]
    common += [("kv.tokens_per_block", 64), ("disagg.transfer_backend", "ucx")]
    common += [("disagg.schedule_styles", [_GF]), ("disagg.kv_layout.dtype", _C.DTYPE_FP8_E4M3)]
    common += [("disagg.kv_layout.layout_fingerprint", b"v2")]
    common += [("disagg.integrity.scheme", _CAP.INTEGRITY_SCHEME_NONE)]
    common += [("disagg.integrity.key_ids", ["k9"]), ("disagg.digest_versions", [2])]
    common += [("disagg.uses_engine_state", False), ("disagg.max_handoff_bytes", 1024)]
    for path, val in [*common, ("tokenizer.files_sha256", b""), ("disagg.phases", [_GEN])]:
        _peer_err(partial(cap_m.validate_reconnect_compatibility, p, _mut(p, path, val)))
    for path, val in [*common, ("disagg.phases", [_CTX]), ("disagg.integrity.key_ids", ["k1"])]:
        _peer_err(partial(cap_m.validate_pd_peer_pair, p, _mut(d, path, val)))


def test_frame_decoder_preserves_signed_handoff_bytes_and_mac() -> None:
    dec = fd_m.FrameDecoder()
    fl = wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA
    fl |= wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE

    def _row(h: int, ex: ProtoMessage | bytes | None, rf: int = fl) -> wire_codec.FrameRow:
        return wire_codec.FrameRow(
            handle=h, tokens=[], finish=_C.FINISH_REASON_CONTEXT_DONE, row_flags=rf, extra=ex
        )

    def _dec(h: int, ex: ProtoMessage | None, seq: int, rf: int = fl) -> fd_m.DecodedRow:
        return dec.decode(wire_codec.encode_frame([_row(h, ex, rf)], frame_seq=seq))[0]

    signed, unsigned = _ho(mac=True), _ho(mac=False)
    r1 = _dec(11, pb.output_pb2.RowExtra(handoff=signed), 1)
    assert r1.finish == _C.FINISH_REASON_CONTEXT_DONE and not r1.tokens and not r1.all_token_ids
    assert r1.handoff is not None and r1.handoff.mac == signed.mac
    assert r1.raw_handoff_bytes == signed.SerializeToString() and dec.get_state(11, 0) is None

    raw_ho = signed.SerializeToString() + b"\x9a\x06\x03xyz"
    assert len(raw_ho) < 128
    row_raw = _row(12, b"\x22" + bytes([len(raw_ho)]) + raw_ho)
    r2 = dec.decode(wire_codec.DecodedFrame(2, 1, 1, 0, [row_raw], [], [], []))[0]
    assert r2.raw_handoff_bytes == raw_ho and r2.handoff is not None and r2.handoff.key_id == "k1"

    r3 = _dec(13, pb.output_pb2.RowExtra(handoff=unsigned), 3)
    assert r3.raw_handoff_bytes == unsigned.SerializeToString()
    bad_rows = [
        (None, wire_codec.ROW_FLAG_REQUEST_DONE),
        (pb.output_pb2.RowExtra(handoff=pb.disagg_pb2.SignedHandoff()), fl),
    ]
    for bad_ex, rf in bad_rows:
        with pytest.raises(err_m.EngineProtocolError):
            _dec(14, bad_ex, 4, rf)

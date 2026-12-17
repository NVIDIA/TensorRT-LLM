# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for gRPC disagg control, capability/peer validation, and FrameDecoder."""

from __future__ import annotations

import asyncio
import logging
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
    d.ctx_forces_single_token = True
    d.queue_age, d.max_handoff_bytes, d.uses_engine_state = d_qa, max_ho, True
    d.digest_versions.append(1)
    d.integrity.scheme = _CAP.INTEGRITY_SCHEME_HMAC_SHA256
    d.integrity.key_ids.extend(keys)
    return c


def _ho(
    *,
    mac: bool = True,
    es: bytes = b"\xaa" * 12,
    style: int = _CF,
    ticket_mac: bool = True,
) -> pb.disagg_pb2.SignedHandoff:
    kv = pb.disagg_pb2.KvHandoff(disagg_request_id=101, ctx_instance_id="ctx-0")
    kv.transfer_backend, kv.schedule_style = "nixl", style
    if style == _CF:
        kv.engine_state = es
        kv.digest_version = 1
        kv.first_gen_tokens.append(42)
    else:
        kv.ctx_endpoint = "10.0.0.1:9001"
        kv.rendezvous_ticket.ctx_instance_id = "ctx-0"
        kv.rendezvous_ticket.transfer_backend = "nixl"
        kv.rendezvous_ticket.endpoint = "10.0.0.1:9001"
        if ticket_mac:
            kv.rendezvous_ticket.key_id = "k1"
            kv.rendezvous_ticket.mac = b"\x02" * 32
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
            assert isinstance(dstat, dict) and dstat["activeHandoffs"] == 2
            assert dstat["acceptedContextOnly"] == 10 and dstat["releasedHandoffs"] == 4
            with pytest.raises(TypeError):
                ctrl_m.parse_disagg_load_info(pb.control_pb2.GetLoadRequest())

            seen_before = list(seen)
            bad_items: list[object] = [[], [("", 1)], [("c", -1)], [("c", True)], [("c", 1 << 64)]]
            bad_items.extend(([("c",)], "c", memoryview(b"ab"), [pb.control_pb2.GetLoadRequest()]))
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
            assert seen == seen_before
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
    for blank_tb in ("", "   "):
        no_tb = cap_m.CapabilityCache(_caps((_CTX,), tb=blank_tb))
        assert not no_tb.supports_disagg and no_tb.disagg_transfer_backend == ""
        with pytest.raises(err_m.EngineRequestError) as exc_unavail:
            no_tb.validate_request(_req(_CTX, cf))
        assert not isinstance(exc_unavail.value, ValueError)
        assert exc_unavail.value.code == _C.ERROR_CODE_DISAGG_UNAVAILABLE
        assert exc_unavail.value.http_status == HTTPStatus.SERVICE_UNAVAILABLE
        assert exc_unavail.value.field == "phase"

    pc = cap_m.CapabilityCache(_caps(tb=" nixl ", styles=(0, _CF, _GF)))
    assert all(getattr(pc, a) for a in props) and pc.disagg_instance_id == "ctx-0"
    assert pc.disagg_phases == frozenset({_CTX}) and pc.disagg_transfer_backend == "nixl"
    assert pc.disagg_schedule_styles == frozenset({_CF, _GF})
    assert pc.disagg_max_handoff_bytes == 4096

    pc.validate_request(_req(_CTX, cf, min_t=10))
    pc.validate_request(_req(_CTX, cf, min_t=10, max_t=128, qa=500))
    pc.validate_request(_req(_CTX, _DP(schedule_style=_GF, request_id=1 << 40)))
    ho, inv, da = _ho(), _C.ERROR_CODE_INVALID_ARGUMENT, _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG
    ho_err = _C.ERROR_CODE_HANDOFF_INVALID
    no_single_c = _caps(tb="nixl")
    no_single_c.disagg.ctx_forces_single_token = False
    _bad(cap_m.CapabilityCache(no_single_c), _req(_CTX, cf), da, "phase")
    _bad(pc, _req(_AGG), _C.ERROR_CODE_PHASE_NOT_SUPPORTED, "phase")
    _bad(pc, _req(_CTX), inv, "disagg")
    _bad(pc, _req(_CTX, cf, min_t=10, max_t=4), inv, "stop.min_tokens")
    _bad(pc, _req(_CTX, _DP(schedule_style=_CF, handoff=ho)), inv, "disagg.handoff")
    _bad(pc, _req(_CTX, _DP()), inv, "disagg.schedule_style")
    _bad(pc, _req(_CTX, _DP(schedule_style=_GF)), inv, "disagg.request_id")
    _bad(pc, _req(_CTX, _DP(schedule_style=_CF, prompt_tail_omitted_tokens=2)), inv)
    _bad(pc, _req(_CTX, cf, n=2), da, "sampling.num_sequences")
    hi_n_c = _caps(tb="nixl")
    hi_n_c.disagg.max_num_sequences = 2
    _bad(cap_m.CapabilityCache(hi_n_c), _req(_CTX, cf, n=2), da, "sampling.num_sequences")
    _bad(pc, _req(_CTX, cf, beam=2), da, "sampling.beam_width")

    no_dqa = cap_m.CapabilityCache(_caps((_AGG, _CTX), d_qa=False))
    assert not no_dqa.supports_disagg_queue_age
    no_dqa.validate_request(_req(_AGG, qa=10))
    no_dqa.validate_request(_req(_CTX, cf, qa=10))
    no_qa_caps = _caps((_AGG, _CTX))
    no_qa_caps.sched.queue_age = False
    no_qa = cap_m.CapabilityCache(no_qa_caps)
    _bad(no_qa, _req(_AGG, qa=10), _C.ERROR_CODE_UNSUPPORTED, "queue_age_us")
    _bad(no_qa, _req(_CTX, cf, qa=10), _C.ERROR_CODE_UNSUPPORTED, "queue_age_us")

    dc = cap_m.CapabilityCache(_caps((_GEN,), max_ho=256))
    dc.validate_request(
        _req(_GEN, _DP(request_id=101, schedule_style=_CF, handoff=ho), prompt=tuple(range(20)))
    )
    dc.validate_request(_req(_GEN, _DP(request_id=101, handoff=ho)))
    _bad(dc, _req(_GEN, _DP()), ho_err, "disagg.handoff")
    _bad(dc, _req(_GEN, _DP(handoff=pb.disagg_pb2.SignedHandoff())), ho_err)
    _bad(dc, _req(_GEN, _DP(request_id=101, handoff=_ho(es=b"\xbb" * 300))), da, "disagg.handoff")
    _bad(dc, _req(_GEN, _DP(schedule_style=_CF, handoff=ho)), ho_err, "disagg.request_id")
    _bad(
        dc,
        _req(_GEN, _DP(request_id=999, schedule_style=_CF, handoff=ho)),
        ho_err,
        "disagg.request_id",
    )
    _bad(
        dc,
        _req(_GEN, _DP(request_id=101, schedule_style=_GF, handoff=ho)),
        da,
        "disagg.schedule_style",
    )
    _sh = pb.disagg_pb2.SignedHandoff
    _bad(
        dc,
        _req(
            _GEN,
            _DP(request_id=101, handoff=_sh(handoff_bytes=b"\xff", mac=b"\x01" * 32, key_id="k1")),
        ),
        ho_err,
        "disagg.handoff",
    )
    for bad_ho in (
        _ho(mac=False),
        _sh(handoff_bytes=ho.handoff_bytes, mac=b"\x01" * 16, key_id="k1"),
        _sh(handoff_bytes=ho.handoff_bytes, mac=b"\x01" * 32, key_id="  "),
        _sh(handoff_bytes=ho.handoff_bytes, mac=b"\x01" * 32, key_id="bad"),
    ):
        _bad(
            dc,
            _req(_GEN, _DP(request_id=101, schedule_style=_CF, handoff=bad_ho)),
            ho_err,
            "disagg.handoff",
        )
    tail_req = _req(_GEN, _DP(request_id=101, handoff=ho, prompt_tail_omitted_tokens=126))
    _bad(dc, tail_req, _C.ERROR_CODE_CONTEXT_TOO_LONG)

    dc_gf = cap_m.CapabilityCache(_caps((_GEN,), styles=(_CF, _GF)))
    gf_ho = _ho(mac=False, style=_GF)
    gf_u = _DP(request_id=101, schedule_style=_GF, handoff=gf_ho)
    dc_gf.validate_request(_req(_GEN, gf_u))
    _bad(
        dc_gf,
        _req(_GEN, _DP(request_id=101, schedule_style=_GF, handoff=_ho(mac=True, style=_GF))),
        ho_err,
        "disagg.handoff",
    )
    _bad(
        dc_gf,
        _req(_GEN, _DP(request_id=101, schedule_style=_GF, handoff=_ho(mac=False))),
        ho_err,
        "disagg.schedule_style",
    )
    _bad(dc_gf, _req(_GEN, gf_u, qa=10), inv, "queue_age_us")
    # Omitted outer schedule_style must never downgrade to GENERATION_FIRST to skip outer MAC.
    _bad(dc_gf, _req(_GEN, _DP(request_id=101, handoff=gf_ho)), ho_err, "disagg.handoff")
    _bad(
        dc_gf,
        _req(_GEN, _DP(request_id=101, handoff=_ho(mac=True, style=_GF))),
        ho_err,
        "disagg.handoff",
    )
    # Generation-first subset and rendezvous_ticket integrity checks.
    _bad(
        dc_gf,
        _req(
            _GEN,
            _DP(
                request_id=101,
                schedule_style=_GF,
                handoff=_ho(mac=False, style=_GF, ticket_mac=False),
            ),
        ),
        ho_err,
        "disagg.handoff",
    )
    kv_extra = pb.disagg_pb2.KvHandoff.FromString(gf_ho.handoff_bytes)
    kv_extra.engine_state = b"extra"
    _bad(
        dc_gf,
        _req(
            _GEN,
            _DP(
                request_id=101,
                schedule_style=_GF,
                handoff=pb.disagg_pb2.SignedHandoff(handoff_bytes=kv_extra.SerializeToString()),
            ),
        ),
        ho_err,
        "disagg.handoff",
    )
    kv_no_tkt = pb.disagg_pb2.KvHandoff.FromString(gf_ho.handoff_bytes)
    kv_no_tkt.ClearField("rendezvous_ticket")
    _bad(
        dc_gf,
        _req(
            _GEN,
            _DP(
                request_id=101,
                schedule_style=_GF,
                handoff=pb.disagg_pb2.SignedHandoff(handoff_bytes=kv_no_tkt.SerializeToString()),
            ),
        ),
        ho_err,
        "disagg.handoff",
    )
    dc_gf_only = cap_m.CapabilityCache(_caps((_GEN,), styles=(_GF,)))
    _bad(dc_gf_only, _req(_GEN, _DP(request_id=101, handoff=ho)), da, "disagg.schedule_style")

    dc_none_c = _caps((_GEN,), styles=(_CF, _GF), keys=())
    dc_none_c.disagg.integrity.scheme = _CAP.INTEGRITY_SCHEME_NONE
    dc_none = cap_m.CapabilityCache(dc_none_c)
    dc_none.validate_request(
        _req(_GEN, _DP(request_id=101, schedule_style=_CF, handoff=_ho(mac=False)))
    )
    dc_none.validate_request(
        _req(
            _GEN,
            _DP(
                request_id=101,
                schedule_style=_GF,
                handoff=_ho(mac=False, style=_GF, ticket_mac=False),
            ),
        )
    )
    _bad(
        dc_none,
        _req(_GEN, _DP(request_id=101, schedule_style=_GF, handoff=gf_ho)),
        ho_err,
        "disagg.handoff",
    )
    for bad_ho in (ho, _sh(handoff_bytes=ho.handoff_bytes, key_id="k1")):
        _bad(
            dc_none,
            _req(_GEN, _DP(request_id=101, schedule_style=_CF, handoff=bad_ho)),
            ho_err,
            "disagg.handoff",
        )
    cap_m.CapabilityCache(_caps((_GEN,), keys=())).validate_request(
        _req(_GEN, _DP(request_id=101, schedule_style=_CF, handoff=ho))
    )
    _bad(
        cap_m.CapabilityCache(_caps((_GEN,), keys=("",))),
        _req(_GEN, _DP(request_id=101, schedule_style=_CF, handoff=ho)),
        ho_err,
        "disagg.handoff",
    )
    dc_bad_sch = _caps((_GEN,), styles=(_CF, _GF))
    dc_bad_sch.disagg.integrity.scheme = 99
    _bad(
        cap_m.CapabilityCache(dc_bad_sch),
        _req(_GEN, _DP(request_id=101, schedule_style=_CF, handoff=ho)),
        ho_err,
    )
    _bad(
        cap_m.CapabilityCache(dc_bad_sch),
        _req(_GEN, _DP(request_id=101, schedule_style=_GF, handoff=gf_ho)),
        ho_err,
    )
    cap_m.CapabilityCache(_caps((_GEN,), bench=True)).validate_request(_req(_GEN, _DP()))


def test_role_reconnect_and_pd_peer_validation(caplog: pytest.LogCaptureFixture) -> None:
    p = _caps((_CTX,), keys=("k2", "k1"))
    d = _caps((_GEN,), keys=("k1", "k2"), max_seq=256, max_ho=8192)
    cap_m.CapabilityCache(p).validate_server_role("context")
    cap_m.validate_server_role(d, "GENERATION")
    cap_m.validate_server_role(_CAP.Capabilities(), "aggregated")
    pub_msg = err_m.error_code_to_public_message(_C.ERROR_CODE_PEER_INCOMPATIBLE)

    def _chk_err(
        call: Callable[[], None],
        exc_cls: type[err_m.EngineClientError],
        secret: str | None = None,
    ) -> None:
        caplog.clear()
        with caplog.at_level(logging.ERROR, logger=cap_m.__name__):
            with pytest.raises(exc_cls) as exc:
                call()
        err = exc.value
        assert not isinstance(err, ValueError)
        if isinstance(err, err_m.EngineStartupError):
            assert err.fatal and str(err) == pub_msg
        else:
            assert isinstance(err, err_m.EngineRequestError)
            assert err.code == _C.ERROR_CODE_PEER_INCOMPATIBLE
            assert err.http_status == HTTPStatus.INTERNAL_SERVER_ERROR
            assert err.engine_message == pub_msg
        if secret is not None:
            assert secret not in str(err) and secret in caplog.text

    _startup_err = partial(_chk_err, exc_cls=err_m.EngineStartupError)
    _peer_err = partial(_chk_err, exc_cls=err_m.EngineRequestError)

    with pytest.raises(err_m.EngineValidationError) as e_arg:
        cap_m.validate_server_role(p, "bogus")
    assert e_arg.value.code == _C.ERROR_CODE_INVALID_ARGUMENT

    def _mut(
        base: pb.capabilities_pb2.Capabilities, path: str, val: object
    ) -> pb.capabilities_pb2.Capabilities:
        out = _CAP.Capabilities()
        out.CopyFrom(base)
        *parents, leaf = path.split(".")
        tgt: object = out
        for part in parents:
            tgt = getattr(tgt, part)
        if val is None:
            cast(ProtoMessage, tgt).ClearField(leaf)
        elif isinstance(val, list):
            getattr(tgt, leaf)[:] = val
        else:
            setattr(tgt, leaf, val)
        return out

    bad_roles: list[tuple[ProtoMessage, str, str | None]] = [
        (p, "generation", None),
        (_caps(tb=""), "context", None),
        (_caps(tb="   "), "context", None),
        (p, "aggregated", None),
        (_mut(p, "disagg.integrity.scheme", 99), "context", "99"),
        (_mut(p, "disagg.integrity.key_ids", []), "context", None),
        (_mut(p, "disagg.integrity.key_ids", ["k1", ""]), "context", None),
        (_mut(p, "disagg.integrity.key_ids", ["   "]), "context", None),
        (_mut(p, "disagg.digest_versions", [0]), "context", None),
        (_mut(p, "disagg.digest_versions", [65536]), "context", None),
        (_mut(p, "disagg.ctx_forces_single_token", False), "context", None),
        (_mut(p, "disagg.kv_layout.layout_fingerprint", b""), "context", None),
        (_mut(d, "disagg.kv_layout.layout_fingerprint", b""), "generation", None),
    ]
    for bc, role, sec in bad_roles:
        _startup_err(partial(cap_m.validate_server_role, bc, role), secret=sec)

    re_p = _caps(keys=("k2", "k3"), max_ho=8192)
    cap_m.validate_reconnect_compatibility(p, re_p, expected_role="context")
    re_d_grow = _caps((_GEN,), keys=("k1", "k2", "k3"))
    cap_m.validate_reconnect_compatibility(_caps((_GEN,), keys=("k1", "k2")), re_d_grow)
    _startup_err(
        partial(
            cap_m.validate_reconnect_compatibility,
            _caps((_GEN,), keys=("k1", "k2")),
            _caps((_GEN,), keys=("k2",)),
        )
    )
    cap_m.validate_pd_peer_pair(cap_m.CapabilityCache(p), cap_m.CapabilityCache(d))
    cap_m.validate_pd_peer_pair(p, _mut(d, "tokenizer.files_sha256", b""))
    cap_m.validate_pd_peer_pair(p, _mut(d, "disagg.max_handoff_bytes", 0))
    cap_m.validate_pd_peer_pair(
        _mut(p, "disagg.digest_versions", []), _mut(d, "disagg.digest_versions", [])
    )
    gf_p = _mut(_mut(p, "disagg.schedule_styles", [_GF]), "disagg.digest_versions", [])
    gf_d = _mut(_mut(d, "disagg.schedule_styles", [_GF]), "disagg.digest_versions", [])
    cap_m.validate_pd_peer_pair(gf_p, gf_d)
    cap_m.validate_pd_peer_pair(gf_p, _mut(d, "disagg.schedule_styles", [_GF]))
    cap_m.validate_pd_peer_pair(
        _mut(p, "disagg.schedule_styles", [_GF]),
        _mut(_mut(d, "disagg.schedule_styles", [_GF]), "disagg.digest_versions", [2]),
    )

    common: list[tuple[str, object]] = [("model", None), ("model.name", "x"), ("model.name", "")]
    common += [("model.architecture", "X"), ("model.architecture", "")]
    common += [("model.vocab_size", 200), ("model.vocab_size", 0)]
    common += [("model.is_encoder_decoder", True), ("model.max_seq_len", 64)]
    common += [("model.max_seq_len", 0), ("tokenizer", None), ("tokenizer.vocab_size", 0)]
    common += [("tokenizer.eos_token_ids", []), ("tokenizer.bos_token_id", None)]
    common += [("tokenizer.files_sha256", b"\x22" * 32), ("kv", None), ("kv.tokens_per_block", 64)]
    common += [("kv.tokens_per_block", 0), ("disagg.transfer_backend", "evil-tb")]
    common += [("disagg.transfer_backend", "   "), ("disagg.schedule_styles", [_GF])]
    common += [("disagg.schedule_styles", [0]), ("disagg.kv_layout.dtype", _C.DTYPE_FP8_E4M3)]
    common += [("disagg.kv_layout.layout_fingerprint", b"v2")]
    common += [("disagg.integrity.scheme", _CAP.INTEGRITY_SCHEME_NONE)]
    common += [("disagg.integrity.scheme", 99), ("disagg.integrity.key_ids", ["k9"])]
    common += [("disagg.integrity.key_ids", ["k1", ""]), ("disagg.digest_versions", [2])]
    common += [("disagg.digest_versions", []), ("disagg.digest_versions", [0])]
    common += [("disagg.digest_versions", [65536]), ("disagg.uses_engine_state", False)]
    common += [("disagg.max_handoff_bytes", 1024)]

    re_extra: list[tuple[str, object]] = [
        ("tokenizer.files_sha256", b""),
        ("disagg.phases", [_GEN]),
        ("disagg.benchmark_gen_only", True),
        ("disagg.supports_release", False),
        ("disagg.ctx_forces_single_token", False),
    ]
    for path, val in [*common, *re_extra]:
        sec = "evil-tb" if val == "evil-tb" else None
        call = partial(cap_m.validate_reconnect_compatibility, p, _mut(p, path, val))
        _startup_err(call, secret=sec)
    dual_ctx = _caps((_AGG, _CTX))
    _startup_err(
        partial(
            cap_m.validate_reconnect_compatibility,
            dual_ctx,
            _mut(dual_ctx, "disagg.ctx_forces_single_token", False),
            expected_role="aggregated",
        )
    )
    cap_m.validate_reconnect_compatibility(_caps((_GEN,), bench=True), _caps((_GEN,), bench=False))
    cap_m.validate_reconnect_compatibility(_mut(p, "disagg.supports_release", False), p)
    p_no_dig = _mut(p, "disagg.digest_versions", [])
    cap_m.validate_reconnect_compatibility(p_no_dig, p_no_dig)
    _startup_err(
        partial(
            cap_m.validate_reconnect_compatibility,
            _mut(p, "disagg.kv_layout.layout_fingerprint", b""),
            _mut(p, "disagg.kv_layout.layout_fingerprint", b""),
        )
    )
    for bad_dig in ([1], [0], [65536]):
        _startup_err(
            partial(
                cap_m.validate_reconnect_compatibility,
                p_no_dig,
                _mut(p_no_dig, "disagg.digest_versions", bad_dig),
            )
        )

    for path, val in [*common, ("disagg.phases", [_CTX]), ("disagg.integrity.key_ids", ["k1"])]:
        sec = "evil-tb" if val == "evil-tb" else None
        _peer_err(partial(cap_m.validate_pd_peer_pair, p, _mut(d, path, val)), secret=sec)
    pd_pairs: list[tuple[tuple[str, object] | None, tuple[str, object] | None]] = [
        (("model.max_seq_len", 0), None),
        (("disagg.max_handoff_bytes", 0), None),
        (("disagg.ctx_forces_single_token", False), None),
        (
            ("disagg.kv_layout.layout_fingerprint", b""),
            ("disagg.kv_layout.layout_fingerprint", b""),
        ),
        (("disagg.schedule_styles", [0, _CF]), ("disagg.schedule_styles", [0, _GF])),
        (("disagg.schedule_styles", []), ("disagg.schedule_styles", [])),
        (("disagg.digest_versions", [0, 1]), ("disagg.digest_versions", [0, 2])),
        (("disagg.digest_versions", [0, 1]), ("disagg.digest_versions", [1])),
        (("disagg.digest_versions", [1, 65536]), ("disagg.digest_versions", [1])),
        (("disagg.digest_versions", [0]), ("disagg.digest_versions", [0])),
        (("disagg.digest_versions", [0]), ("disagg.digest_versions", [])),
        (("disagg.digest_versions", []), ("disagg.digest_versions", [0])),
        (("disagg.digest_versions", [65536]), ("disagg.digest_versions", [65536])),
        (("disagg.digest_versions", []), ("disagg.digest_versions", [1])),
        (("disagg.integrity.scheme", 99), ("disagg.integrity.scheme", 99)),
        (("disagg.integrity.key_ids", [""]), ("disagg.integrity.key_ids", [""])),
    ]
    for pm, dm in pd_pairs:
        _peer_err(
            partial(
                cap_m.validate_pd_peer_pair, _mut(p, *pm) if pm else p, _mut(d, *dm) if dm else d
            )
        )


def test_frame_decoder_preserves_signed_handoff_bytes_and_mac() -> None:
    dec = fd_m.FrameDecoder()
    fl = wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA
    fl |= wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE

    def _row(
        h: int, ex: ProtoMessage | None, rf: int = fl, row_seq: int = 0
    ) -> wire_codec.FrameRow:
        return wire_codec.FrameRow(
            handle=h,
            seq=row_seq,
            tokens=[],
            finish=_C.FINISH_REASON_CONTEXT_DONE,
            row_flags=rf,
            extra=ex,
        )

    def _dec(
        h: int, ex: ProtoMessage | None, seq: int, rf: int = fl, row_seq: int = 0
    ) -> fd_m.DecodedRow:
        return dec.decode(wire_codec.encode_frame([_row(h, ex, rf, row_seq)], frame_seq=seq))[0]

    signed, unsigned = _ho(mac=True), _ho(mac=False)
    r1 = _dec(11, pb.output_pb2.RowExtra(handoff=signed), 1)
    assert r1.finish == _C.FINISH_REASON_CONTEXT_DONE and not r1.tokens and not r1.all_token_ids
    assert r1.handoff is not None and r1.handoff.mac == signed.mac
    assert r1.raw_handoff_bytes == signed.SerializeToString() and dec.get_state(11, 0) is None
    r1_repr = repr(r1)
    assert "handoff" not in r1_repr and "raw_handoff_bytes" not in r1_repr
    assert "k1" not in r1_repr and repr(signed.mac) not in r1_repr

    raw_ho = signed.SerializeToString() + b"\x9a\x06\x03xyz"
    ho_unknown = pb.disagg_pb2.SignedHandoff.FromString(raw_ho)
    wire_frame = wire_codec.encode_frame_bytes(
        [_row(12, pb.output_pb2.RowExtra(handoff=ho_unknown))], frame_seq=2
    )
    r2 = dec.decode(wire_codec.decode_frame_bytes(wire_frame))[0]
    assert r2.raw_handoff_bytes == raw_ho and r2.handoff is not None and r2.handoff.key_id == "k1"
    srv_msg = wire_codec.encode_frame_bytes(
        [_row(13, pb.output_pb2.RowExtra(handoff=ho_unknown))], frame_seq=3, server_message=True
    )
    kind, payload = wire_codec.parse_server_message(srv_msg)
    assert kind == "frame" and isinstance(payload, wire_codec.DecodedFrame)
    r2_srv = dec.decode(payload)[0]
    assert r2_srv.raw_handoff_bytes is not None and r2_srv.raw_handoff_bytes == raw_ho
    unpacked = wire_codec.verify_and_unpack_handoff(
        pb.disagg_pb2.SignedHandoff.FromString(r2_srv.raw_handoff_bytes), {"k1": b"secret"}
    )
    assert unpacked.disagg_request_id == 101

    r3 = _dec(14, pb.output_pb2.RowExtra(handoff=unsigned), 4)
    assert r3.raw_handoff_bytes == unsigned.SerializeToString()
    bad_rows = [
        (None, wire_codec.ROW_FLAG_REQUEST_DONE),
        (pb.output_pb2.RowExtra(handoff=pb.disagg_pb2.SignedHandoff()), fl),
    ]
    for bad_ex, rf in bad_rows:
        with pytest.raises(err_m.EngineProtocolError):
            _dec(15, bad_ex, 5, rf)
    r_seq1 = _dec(16, None, 6, wire_codec.ROW_FLAG_REQUEST_DONE, row_seq=1)
    assert r_seq1.seq == 1 and r_seq1.handoff is None and r_seq1.raw_handoff_bytes is None
    with pytest.raises(err_m.EngineProtocolError):
        _dec(17, pb.output_pb2.RowExtra(handoff=pb.disagg_pb2.SignedHandoff()), 7, fl, row_seq=1)


def test_gen_first_routing_k1_role_k2_prompt_tail_and_subagent_affinity() -> None:
    # K1: GENERATION_FIRST unsigned KvHandoff routing fields must match rendezvous_ticket & engine.
    dc_gf = cap_m.CapabilityCache(_caps((_GEN,), styles=(_CF, _GF)))
    base_gf = _ho(mac=False, style=_GF)
    dc_gf.validate_request(_req(_GEN, _DP(request_id=101, schedule_style=_GF, handoff=base_gf)))

    def _mut_gf(**changes: object) -> pb.disagg_pb2.SignedHandoff:
        kv = pb.disagg_pb2.KvHandoff.FromString(base_gf.handoff_bytes)
        for path, val in changes.items():
            if path.startswith("t."):
                attr = path[2:]
                if val is None:
                    kv.rendezvous_ticket.ClearField(attr)
                else:
                    setattr(kv.rendezvous_ticket, attr, val)
            else:
                if val is None:
                    kv.ClearField(path)
                else:
                    setattr(kv, path, val)
        return pb.disagg_pb2.SignedHandoff(handoff_bytes=kv.SerializeToString())

    for bad_gf in (
        _mut_gf(ctx_instance_id="other-ctx"),
        _mut_gf(transfer_backend="ucx"),
        _mut_gf(transfer_backend="ucx", **{"t.transfer_backend": "ucx"}),
        _mut_gf(ctx_endpoint="10.0.0.2:9001"),
        _mut_gf(ctx_endpoint="", **{"t.endpoint": ""}),
        _mut_gf(ctx_dp_rank=0),
        _mut_gf(**{"t.attention_dp_rank": 0}),
        _mut_gf(ctx_dp_rank=1, **{"t.attention_dp_rank": 0}),
    ):
        _bad(
            dc_gf,
            _req(_GEN, _DP(request_id=101, schedule_style=_GF, handoff=bad_gf)),
            _C.ERROR_CODE_HANDOFF_INVALID,
            "disagg.handoff",
        )
    # Matching dp_rank=0 on both kv and ticket passes.
    dc_gf.validate_request(
        _req(
            _GEN,
            _DP(
                request_id=101,
                schedule_style=_GF,
                handoff=_mut_gf(ctx_dp_rank=0, **{"t.attention_dp_rank": 0}),
            ),
        )
    )

    # K2: validate_server_role rejects empty/blank instance_id or empty schedule_styles.
    for role_name, phase_val in (("context", _CTX), ("generation", _GEN)):
        c_no_inst = _caps((phase_val,))
        c_no_inst.disagg.instance_id = "   "
        with pytest.raises(err_m.EngineStartupError):
            cap_m.validate_server_role(c_no_inst, role_name)
        c_no_styles = _caps((phase_val,), styles=())
        with pytest.raises(err_m.EngineStartupError):
            cap_m.validate_server_role(c_no_styles, role_name)

    # prompt_tail_omitted_tokens > 0 mutual exclusions (digest, penalties, prompt_logprobs).
    dc_caps = _caps((_GEN,), max_ho=4096)
    dc_caps.sampling.repetition_penalty.kind = _CAP.PARAM_DOMAIN_KIND_ANY
    dc_caps.sampling.presence_penalty.kind = _CAP.PARAM_DOMAIN_KIND_ANY
    dc_caps.logprobs.prompt.supported = True
    dc_caps.logprobs.prompt.max_top_k = 5
    dc_caps.logprobs.rank = True
    dc_plain = cap_m.CapabilityCache(dc_caps)
    kv_nodig = pb.disagg_pb2.KvHandoff.FromString(_ho().handoff_bytes)
    kv_nodig.digest_version = 0
    ho_nodig = wire_codec.sign_handoff(kv_nodig, key=b"secret", key_id="k1")
    ok_tail = _req(
        _GEN,
        _DP(request_id=101, schedule_style=_CF, handoff=ho_nodig, prompt_tail_omitted_tokens=4),
    )
    dc_plain.validate_request(ok_tail)

    # Digest version != 0 rejected for prompt_tail_omitted_tokens > 0.
    _bad(
        dc_plain,
        _req(
            _GEN,
            _DP(request_id=101, schedule_style=_CF, handoff=_ho(), prompt_tail_omitted_tokens=4),
        ),
        _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
        "disagg.prompt_tail_omitted_tokens",
    )
    # Penalties rejected.
    req_pen = _req(
        _GEN,
        _DP(request_id=101, schedule_style=_CF, handoff=ho_nodig, prompt_tail_omitted_tokens=4),
    )
    req_pen.sampling.repetition_penalty = 1.2
    _bad(
        dc_plain, req_pen, _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG, "disagg.prompt_tail_omitted_tokens"
    )
    # prompt_logprobs rejected.
    req_plp = _req(
        _GEN,
        _DP(request_id=101, schedule_style=_CF, handoff=ho_nodig, prompt_tail_omitted_tokens=4),
    )
    req_plp.output.prompt_logprobs = 1
    _bad(
        dc_plain, req_plp, _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG, "disagg.prompt_tail_omitted_tokens"
    )

    # Phased sched.subagent_affinity_id: PHASE_CONTEXT_ONLY only + non-empty trimmed conversation_id.
    pc_sub_caps = _caps((_CTX,))
    pc_sub_caps.sched.subagent_affinity = True
    pc_sub = cap_m.CapabilityCache(pc_sub_caps)
    r_ctx_ok = _req(_CTX, _DP(schedule_style=_CF))
    r_ctx_ok.sched.conversation_id = "conv-1"
    r_ctx_ok.sched.subagent_affinity_id = "parent-1"
    pc_sub.validate_request(r_ctx_ok)

    r_ctx_no_conv = _req(_CTX, _DP(schedule_style=_CF))
    r_ctx_no_conv.sched.subagent_affinity_id = "parent-1"
    _bad(pc_sub, r_ctx_no_conv, _C.ERROR_CODE_INVALID_ARGUMENT, "sched.conversation_id")

    r_ctx_blank_conv = _req(_CTX, _DP(schedule_style=_CF))
    r_ctx_blank_conv.sched.conversation_id = "   "
    r_ctx_blank_conv.sched.subagent_affinity_id = "parent-1"
    _bad(pc_sub, r_ctx_blank_conv, _C.ERROR_CODE_INVALID_ARGUMENT, "sched.conversation_id")

    r_ctx_blank_sub = _req(_CTX, _DP(schedule_style=_CF))
    r_ctx_blank_sub.sched.conversation_id = "conv-1"
    r_ctx_blank_sub.sched.subagent_affinity_id = "  "
    _bad(pc_sub, r_ctx_blank_sub, _C.ERROR_CODE_INVALID_ARGUMENT, "sched.subagent_affinity_id")

    dc_sub_caps = _caps((_GEN,))
    dc_sub_caps.sched.subagent_affinity = True
    dc_sub = cap_m.CapabilityCache(dc_sub_caps)
    r_gen_sub = _req(_GEN, _DP(request_id=101, schedule_style=_CF, handoff=_ho()))
    r_gen_sub.sched.conversation_id = "conv-1"
    r_gen_sub.sched.subagent_affinity_id = "parent-1"
    _bad(dc_sub, r_gen_sub, _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG, "sched.subagent_affinity_id")

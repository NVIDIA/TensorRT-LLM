# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end gRPC tests for ControlService (all 13 RPCs) and grpc.health.v1."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import logging
import os
import sys
import threading
import time
import types
from collections.abc import AsyncIterator, Awaitable
from pathlib import Path
from types import ModuleType

import grpc
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc


def _load_local_conftest() -> ModuleType:
    name = "_trtllm_executor_grpc_conftest"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().with_name("conftest.py")
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_local_conftest = _load_local_conftest()
FakeAsyncLLM = _local_conftest.FakeAsyncLLM
FakeLLM = _local_conftest.FakeLLM
FakeRequestHandle = _local_conftest.FakeRequestHandle
FakeResult = _local_conftest.FakeResult
run_async = _local_conftest.run_async
running_server = _local_conftest.running_server
running_server_channel = _local_conftest.running_server_channel

from tensorrt_llm.contracts.engine.v1 import bindings as pb  # noqa: E402
from tensorrt_llm.contracts.engine.v1 import grpc_stubs  # noqa: E402
from tensorrt_llm.executor.grpc import EngineGrpcServer  # noqa: E402
from tensorrt_llm.executor.grpc.control_servicer import (  # noqa: E402
    _ADMIN_API_KEY_HEADER,
    LoraRegistry,
    _convert_iteration_stat,
    _convert_kv_event,
)
from tensorrt_llm.executor.grpc.server import (  # noqa: E402
    _SERVER_OPTIONS,
    _clamp_session_limits_overrides,
    _merge_server_options,
)

_TEST_ADMIN_API_KEY = "test-admin-secret-key"
_TEST_ADMIN_METADATA: tuple[tuple[str, str], ...] = ((_ADMIN_API_KEY_HEADER, _TEST_ADMIN_API_KEY),)

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


@contextlib.asynccontextmanager
async def _control_client(
    llm: object,
    model: str = "fake-model",
    **server_kwargs: object,
) -> AsyncIterator[tuple[EngineGrpcServer, grpc_stubs.ControlServiceStub, grpc.aio.Channel]]:
    """Start an EngineGrpcServer and yield ``(server, ControlServiceStub, channel)``."""
    async with running_server_channel(llm, model, **server_kwargs) as (server, ch):
        yield server, grpc_stubs.ControlServiceStub(ch), ch


async def _assert_rpc_error(
    call: Awaitable[object],
    expected_code: grpc.StatusCode,
) -> grpc.aio.AioRpcError:
    """Await a gRPC call and assert it fails with ``expected_code``."""
    with pytest.raises(grpc.aio.AioRpcError) as exc_info:
        await call
    assert exc_info.value.code() == expected_code
    return exc_info.value


async def _open_iter_stats_session(
    sess_stub: grpc_stubs.SessionServiceStub,
    frontend_label: str,
) -> grpc.aio.StreamStreamCall[object, object]:
    """Open a SessionService stream subscribed to iteration stats and verify acceptance."""
    stream = sess_stub.Stream()
    await stream.write(
        pb.session_pb2.ClientMessage(
            open=pb.session_pb2.SessionOpen(
                version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                frontend_label=frontend_label,
                want=pb.session_pb2.SessionPreferences(want_iteration_stats=True),
            )
        )
    )
    first_msg = await asyncio.wait_for(stream.read(), timeout=2.0)
    assert first_msg.WhichOneof("payload") == "accepted"
    return stream


def _lora_load_request(
    adapter_id: int,
    name: str,
    path: str,
    *,
    fmt: int | None = None,
) -> object:
    info_kwargs: dict[str, object] = {"adapter_id": adapter_id, "name": name, "path": path}
    if fmt is not None:
        info_kwargs["format"] = fmt
    return pb.control_pb2.LoraLoadRequest(adapter=pb.common_pb2.LoraAdapterInfo(**info_kwargs))


def _last_admin_payload(llm: FakeLLM) -> dict[str, object]:
    payload = llm.admin_log[-1][1]
    assert isinstance(payload, dict)
    return payload


def _assert_all_admin_caps_false(server: EngineGrpcServer) -> None:
    cap_admin = server.capabilities.admin
    assert cap_admin.profile is False
    assert cap_admin.sleep_wakeup is False
    assert cap_admin.update_weights is False
    assert cap_admin.reset_prefix_cache is False
    assert cap_admin.truncate_kv is False
    assert cap_admin.memory_status is False
    assert cap_admin.memory_report is False


def test_control_service_info_health_load_kv_stats_transceiver() -> None:
    async def _run() -> None:
        now_ns = time.time_ns()
        llm = FakeLLM(
            enable_attention_dp=True,
            tp=2,
            per_dp_ranks=[
                {
                    "rank": 0,
                    "runningRequests": 1,
                    "queuedRequests": 0,
                    "usedKvBlocks": 40,
                    "totalKvBlocks": 512,
                    "runningTokens": 128,
                    "waitingTokens": 0,
                    "timestampUnixNanos": now_ns,
                },
                {
                    "rank": 1,
                    "runningRequests": 2,
                    "queuedRequests": 1,
                    "usedKvBlocks": 60,
                    "totalKvBlocks": 512,
                    "runningTokens": 256,
                    "waitingTokens": 32,
                    "timestampUnixNanos": now_ns,
                },
            ],
        )
        kv_sources = [
            pb.capabilities_pb2.KvEventSourceInfo(
                transport="zmq",
                encoding="msgpack",
                schema_version=1,
                endpoint="tcp://127.0.0.1:5557",
                topic="kv",
                dp_rank=0,
            )
        ]
        async with _control_client(
            llm,
            "model-a",
            instance_id="ctx-01",
            kv_event_sources=kv_sources,
            diag_info={"host_arch": "x86_64"},
        ) as (_server, ctl, _ch):
            # GetInfo
            info = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
            assert info.server.version.major == 1
            assert info.server.version.minor == 1
            assert info.capabilities.model.name == "model-a"
            assert info.capabilities.disagg.instance_id == "ctx-01"
            assert info.capabilities.mm.image_routing_version == 1
            assert len(info.capabilities.kv.events.sources) == 1
            assert info.server.startup_metrics_ms["py_executor.init_ms"] == pytest.approx(120.0)
            assert info.server.startup_metrics_ms["model_loader.load_ms"] == pytest.approx(340.0)
            assert "py_executor.backend" not in info.server.startup_metrics_ms
            assert info.diag.ext_namespace == "diag"

            # Health (without and with 1-token internal probe)
            h1 = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
            assert h1.state == pb.control_pb2.HEALTH_STATE_SERVING
            check_names = {c.name for c in h1.checks}
            assert {"executor_loop", "adapter", "transceiver"} <= check_names

            h2 = await ctl.Health(pb.control_pb2.HealthRequest(probe=True))
            assert h2.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert any(c.name == "inference_probe" and c.ok for c in h2.checks)

            # GetLoad (sampled_at_unix_nanos + per_dp_rank)
            load = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
            assert load.HasField("sampled_at_unix_nanos")
            assert load.sampled_at_unix_nanos > 0
            assert load.kv_blocks_used == 128
            assert load.kv_blocks_total == 1024
            assert len(load.per_dp_rank) == 2
            assert load.per_dp_rank[0].dp_rank == 0
            assert load.per_dp_rank[0].HasField("sampled_at_unix_nanos")
            assert load.per_dp_rank[1].dp_rank == 1
            assert load.per_dp_rank[1].running_requests == 2

            # GetKvCapacity
            kv_cap = await ctl.GetKvCapacity(pb.control_pb2.GetKvCapacityRequest())
            assert kv_cap.max_blocks == 1024
            assert kv_cap.tokens_per_block == 32
            assert kv_cap.max_tokens == 1024 * 32
            assert kv_cap.host_blocks == 256

            # GetIterationStats
            llm._iter_stats_queue.extend(
                [
                    {
                        "iter": 10,
                        "iterLatencyMS": 3.5,
                        "numActiveRequests": 2,
                        "kvCacheStats": {"maxNumBlocks": 1024, "usedNumBlocks": 100},
                        "schedulerMode": "overlap",
                    },
                    {
                        "iter": 11,
                        "iterLatencyMS": 4.2,
                        "numActiveRequests": 3,
                        "requestStats": [
                            {
                                "id": 1,
                                "stage": "generation_in_progress",
                                "numGeneratedTokens": 5,
                            }
                        ],
                    },
                ]
            )
            st_all = await ctl.GetIterationStats(pb.control_pb2.GetIterationStatsRequest())
            assert [s.iter for s in st_all.stats] == [10, 11]
            assert st_all.stats[0].kv.used_num_blocks == 100
            assert st_all.stats[1].request_stats[0].num_generated_tokens == 5

            st_since = await ctl.GetIterationStats(
                pb.control_pb2.GetIterationStatsRequest(since_iter=10, max_count=5)
            )
            assert [s.iter for s in st_since.stats] == [11]

            # GetTransceiverState
            tr = await ctl.GetTransceiverState(pb.control_pb2.GetTransceiverStateRequest())
            assert tr.state == b"\xde\xad\xbe\xef"

    run_async(_run())


def test_control_kv_events_pull_and_subscribe() -> None:
    async def _run() -> None:
        llm = FakeLLM(kv_events_enabled=True)
        async with _control_client(llm, "model-kv") as (server, ctl, _ch):
            # Publish 2 KV events and verify SubscribeKvEvents with from_event_id.
            await server.control_servicer.publish_kv_events(
                [
                    {
                        "event_id": 1,
                        "window_size": 0,
                        "attention_dp_rank": 0,
                        "data": {"type": "created", "num_blocks_per_cache_level": [1024]},
                    },
                    {
                        "event_id": 2,
                        "window_size": 0,
                        "attention_dp_rank": 0,
                        "data": {
                            "type": "stored",
                            "parent_hash": 0,
                            "blocks": [
                                {
                                    "block_hash": 999,
                                    "tokens": [{"token_id": 10, "token_extra_id": 0}],
                                    "cache_level": 0,
                                    "priority": 35,
                                    "mm_keys": [
                                        {"hash": "aa" * 32, "uuid": "img-1", "start_offset": 0}
                                    ],
                                }
                            ],
                        },
                    },
                ]
            )

            # Subscribe starting after event_id=1 -> receives event 2, then dynamically event 3.
            stream = ctl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(from_event_id=1),
                timeout=5.0,
            )
            batch1 = await asyncio.wait_for(stream.read(), timeout=2.0)
            assert [e.event_id for e in batch1.events] == [2]
            assert batch1.events[0].kind == pb.stats_pb2.KV_EVENT_KIND_STORED
            assert batch1.events[0].stored.blocks[0].mm_keys[0].uuid == "img-1"

            async def _push_later() -> None:
                await asyncio.sleep(0.05)
                await server.control_servicer.publish_kv_events(
                    [
                        {
                            "event_id": 3,
                            "window_size": 0,
                            "data": {"type": "removed", "block_hashes": [999]},
                        }
                    ]
                )

            push_task = asyncio.create_task(_push_later())
            batch2 = await asyncio.wait_for(stream.read(), timeout=2.0)
            await push_task
            assert [e.event_id for e in batch2.events] == [3]
            assert batch2.events[0].kind == pb.stats_pb2.KV_EVENT_KIND_REMOVED
            stream.cancel()

            # GetKvEvents (unary pull)
            pulled = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=2))
            assert len(pulled.events) == 2

    run_async(_run())


def test_control_release_handoffs_default_unimplemented_and_custom_4_states() -> None:
    async def _run() -> None:
        # 1) Default trtllm-engine: supports_release = False -> UNIMPLEMENTED.
        async with _control_client(FakeLLM(disagg_backend="nixl"), "m1", instance_id="ctx-def") as (
            _s1,
            ctl,
            _ch,
        ):
            await _assert_rpc_error(
                ctl.ReleaseHandoffs(
                    pb.control_pb2.ReleaseHandoffsRequest(
                        items=[
                            pb.disagg_pb2.HandoffKey(ctx_instance_id="ctx-def", disagg_request_id=1)
                        ]
                    )
                ),
                grpc.StatusCode.UNIMPLEMENTED,
            )

        # 2) Backend implementing release_handoffs -> supports_release = True + all 4 states.
        def _release(_keys: list[tuple[str, int]]) -> list[str]:
            return ["released", "not_found", "in_transfer", "pending_cancelled"]

        llm_rel = FakeLLM(disagg_backend="nixl", release_handoffs_fn=_release)
        async with _control_client(llm_rel, "m2", instance_id="ctx-rel") as (_s2, ctl, _ch):
            info = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
            assert info.capabilities.disagg.supports_release is True

            # Mismatched ctx_instance_id -> INVALID_ARGUMENT.
            await _assert_rpc_error(
                ctl.ReleaseHandoffs(
                    pb.control_pb2.ReleaseHandoffsRequest(
                        items=[
                            pb.disagg_pb2.HandoffKey(
                                ctx_instance_id="wrong-inst", disagg_request_id=1
                            )
                        ]
                    )
                ),
                grpc.StatusCode.INVALID_ARGUMENT,
            )

            # Valid 4-state response.
            resp = await ctl.ReleaseHandoffs(
                pb.control_pb2.ReleaseHandoffsRequest(
                    items=[
                        pb.disagg_pb2.HandoffKey(ctx_instance_id="ctx-rel", disagg_request_id=i)
                        for i in (10, 11, 12, 13)
                    ]
                )
            )
            assert [r.status for r in resp.results] == [
                pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED,
                pb.control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND,
                pb.control_pb2.RELEASE_HANDOFF_STATUS_IN_TRANSFER,
                pb.control_pb2.RELEASE_HANDOFF_STATUS_PENDING_CANCELLED,
            ]

    run_async(_run())


def test_control_lora_lifecycle_conflict_and_allowed_lora_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _run() -> None:
        async with _control_client(FakeLLM(lora_max=4), "m-lora") as (_server, ctl, _ch):
            r1 = await ctl.LoraLoad(
                _lora_load_request(7, "chat-lora", "/loras/v1", fmt=pb.common_pb2.LORA_FORMAT_HF)
            )
            assert r1.adapter.adapter_id == 7

            # Idempotent reload with identical path succeeds.
            r1_dup = await ctl.LoraLoad(_lora_load_request(7, "chat-lora", "/loras/v1"))
            assert r1_dup.adapter.adapter_id == 7

            # Conflicting path for same adapter_id -> ALREADY_EXISTS.
            await _assert_rpc_error(
                ctl.LoraLoad(_lora_load_request(7, "chat-lora-2", "/loras/v2")),
                grpc.StatusCode.ALREADY_EXISTS,
            )

            listed = await ctl.LoraList(pb.control_pb2.LoraListRequest())
            assert [a.adapter_id for a in listed.adapters] == [7]

            await ctl.LoraUnload(pb.control_pb2.LoraUnloadRequest(adapter_id=7))
            listed2 = await ctl.LoraList(pb.control_pb2.LoraListRequest())
            assert len(listed2.adapters) == 0

            # Path binding persists even after unload (engine keeps weights under that id).
            await _assert_rpc_error(
                ctl.LoraLoad(_lora_load_request(7, "chat-lora-2", "/loras/v2")),
                grpc.StatusCode.ALREADY_EXISTS,
            )

        # TLLM_ENGINE_GRPC_ALLOWED_LORA_DIR restricts LoraLoad paths to the allowlist root.
        lora_root = tmp_path / "loras_allowed"
        lora_ok = lora_root / "v1"
        lora_ok.mkdir(parents=True)
        outside = tmp_path / "loras_outside"
        outside.mkdir()
        escape_link = lora_root / "escape"
        escape_link.symlink_to(outside)

        monkeypatch.setenv("TLLM_ENGINE_GRPC_ALLOWED_LORA_DIR", str(lora_root))
        async with _control_client(FakeLLM(lora_max=4), "m-lora-sandbox") as (_s_env, ctl, _ch):
            ok_resp = await ctl.LoraLoad(_lora_load_request(11, "ok-lora", str(lora_ok)))
            assert ok_resp.adapter.adapter_id == 11

            for bad_path in (str(outside), str(escape_link), "../loras_outside"):
                await _assert_rpc_error(
                    ctl.LoraLoad(_lora_load_request(12, "bad-lora", bad_path)),
                    grpc.StatusCode.INVALID_ARGUMENT,
                )

    run_async(_run())


def test_control_admin_all_9_subcommands_and_capability_gating(tmp_path: Path) -> None:
    async def _run() -> None:
        # 1) All 9 Admin subcommands (including get_memory_report) opted in -> all succeed.
        llm_all = FakeLLM(
            enable_admin=True,
            memory_reports=[{"rank": 0, "allocated_bytes": 4096, "reserved_bytes": 8192}],
        )
        prof_root = tmp_path / "profiles"
        prof_root.mkdir()
        prof_sub = prof_root / "run1"
        async with _control_client(
            llm_all,
            "m-admin",
            admin_capabilities={
                "profile": True,
                "sleep_wakeup": True,
                "update_weights": True,
                "reset_prefix_cache": True,
                "truncate_kv": True,
                "memory_status": True,
                "memory_report": True,
            },
            admin_api_key=_TEST_ADMIN_API_KEY,
            allowed_profile_dir=str(prof_root),
        ) as (_s_all, ctl, _ch):
            for req in (
                pb.control_pb2.AdminRequest(
                    start_profile=pb.control_pb2.StartProfileCommand(
                        output_dir=str(prof_sub), num_steps=5, start_step=1, activities=["cpu"]
                    )
                ),
                pb.control_pb2.AdminRequest(stop_profile=pb.control_pb2.StopProfileCommand()),
                pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand(tags=["kv_cache"])),
            ):
                resp = await ctl.Admin(req, metadata=_TEST_ADMIN_METADATA)
                assert resp.message == "ok"

            ms = await ctl.Admin(
                pb.control_pb2.AdminRequest(
                    get_memory_status=pb.control_pb2.GetMemoryStatusCommand()
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert ms.memory_status.state == pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED
            assert list(ms.memory_status.parked_tags) == ["kv_cache"]

            mr = await ctl.Admin(
                pb.control_pb2.AdminRequest(
                    get_memory_report=pb.control_pb2.GetMemoryReportCommand()
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert mr.WhichOneof("result") == "memory_report"
            assert len(mr.memory_report.reports_json) == 1
            parsed_report = json.loads(mr.memory_report.reports_json[0])
            assert parsed_report["rank"] == 0
            assert parsed_report["allocated_bytes"] == 4096

            for req in (
                pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand(tags=["kv_cache"])),
                pb.control_pb2.AdminRequest(
                    update_weights=pb.control_pb2.UpdateWeightsCommand(
                        weights={"w0": "handle0"}, finalize=False
                    )
                ),
                pb.control_pb2.AdminRequest(
                    reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
                ),
                pb.control_pb2.AdminRequest(
                    truncate_kv=pb.control_pb2.TruncateKvCommand(
                        entries=[
                            pb.control_pb2.TruncateKvEntry(
                                prefix_tokens=[1, 2, 3, 4], num_tokens_to_keep=2
                            )
                        ]
                    )
                ),
            ):
                resp = await ctl.Admin(req, metadata=_TEST_ADMIN_METADATA)
                assert resp.message == "ok"

            assert [name for name, _ in llm_all.admin_log] == [
                "start_profile",
                "stop_profile",
                "release",
                "get_memory_status",
                "get_memory_report",
                "resume",
                "update_weights",
                "reset_prefix_cache",
                "truncate_kv",
            ]

        # 2) Admin disabled -> all 9 subcommands return UNIMPLEMENTED.
        async with _control_client(FakeLLM(enable_admin=False), "m-noadmin") as (
            _s_none,
            ctl,
            _ch,
        ):
            commands = [
                pb.control_pb2.AdminRequest(start_profile=pb.control_pb2.StartProfileCommand()),
                pb.control_pb2.AdminRequest(stop_profile=pb.control_pb2.StopProfileCommand()),
                pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand()),
                pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand()),
                pb.control_pb2.AdminRequest(update_weights=pb.control_pb2.UpdateWeightsCommand()),
                pb.control_pb2.AdminRequest(
                    reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
                ),
                pb.control_pb2.AdminRequest(truncate_kv=pb.control_pb2.TruncateKvCommand()),
                pb.control_pb2.AdminRequest(
                    get_memory_status=pb.control_pb2.GetMemoryStatusCommand()
                ),
                pb.control_pb2.AdminRequest(
                    get_memory_report=pb.control_pb2.GetMemoryReportCommand()
                ),
            ]
            for req in commands:
                await _assert_rpc_error(ctl.Admin(req), grpc.StatusCode.UNIMPLEMENTED)

    run_async(_run())


def test_grpc_health_v1_four_service_names_mapping() -> None:
    """Verify grpc.health.v1.Health mapping across all HealthState values."""

    async def _run() -> None:
        async with running_server_channel(FakeLLM(), "m-health") as (server, ch):
            hstub = health_pb2_grpc.HealthStub(ch)

            async def _check_all() -> dict[str, int]:
                res: dict[str, int] = {}
                for svc in ("", "liveness", "readiness", "inference"):
                    resp = await hstub.Check(health_pb2.HealthCheckRequest(service=svc))
                    res[svc] = resp.status
                return res

            S = health_pb2.HealthCheckResponse.SERVING
            NS = health_pb2.HealthCheckResponse.NOT_SERVING

            transitions: list[tuple[int, dict[str, int]]] = [
                # SERVING: all 4 SERVING
                (
                    pb.control_pb2.HEALTH_STATE_SERVING,
                    {"": S, "liveness": S, "readiness": S, "inference": S},
                ),
                # DEGRADED: all 4 SERVING
                (
                    pb.control_pb2.HEALTH_STATE_DEGRADED,
                    {"": S, "liveness": S, "readiness": S, "inference": S},
                ),
                # STARTING: liveness SERVING, readiness/"",inference NOT_SERVING
                (
                    pb.control_pb2.HEALTH_STATE_STARTING,
                    {"": NS, "liveness": S, "readiness": NS, "inference": NS},
                ),
                # NOT_SERVING: liveness SERVING, readiness/"",inference NOT_SERVING
                (
                    pb.control_pb2.HEALTH_STATE_NOT_SERVING,
                    {"": NS, "liveness": S, "readiness": NS, "inference": NS},
                ),
                # DEAD (sticky): all 4 NOT_SERVING
                (
                    pb.control_pb2.HEALTH_STATE_DEAD,
                    {"": NS, "liveness": NS, "readiness": NS, "inference": NS},
                ),
                # Sticky check: cannot recover from DEAD back to SERVING
                (
                    pb.control_pb2.HEALTH_STATE_SERVING,
                    {"": NS, "liveness": NS, "readiness": NS, "inference": NS},
                ),
            ]
            for state, expected in transitions:
                await server.health_servicer.set_state(state)
                assert await _check_all() == expected

            # Unknown service -> NOT_FOUND
            await _assert_rpc_error(
                hstub.Check(health_pb2.HealthCheckRequest(service="does_not_exist")),
                grpc.StatusCode.NOT_FOUND,
            )

    run_async(_run())


def test_kv_events_all_blocks_cleared_and_independent_push_pull_cursors() -> None:
    """Verify all_blocks_cleared mapping, bind conflict error, and independent push/pull cursors."""

    async def _run() -> None:
        llm = FakeLLM()
        async with _control_client(llm, "m-kv") as (server, ctl, _ch):
            # Binding to the same occupied port with SO_REUSEPORT=0 raises RuntimeError immediately.
            with pytest.raises(RuntimeError, match="Failed to bind"):
                EngineGrpcServer(
                    "127.0.0.1",
                    server.port,
                    llm,
                    "m-dup",
                    health_check_interval_s=0,
                    server_options=[("grpc.so_reuseport", 0)],
                    server_impl="python",
                )

            # all_blocks_cleared maps to KV_EVENT_KIND_ALL_CLEARED.
            await server.control_servicer.publish_kv_events(
                [
                    {"event_id": 1, "data": {"type": "all_blocks_cleared"}},
                    {"event_id": 2, "data": {"type": "removed", "block_hashes": [10]}},
                ]
            )
            # Pull via GetKvEvents first; ring must NOT be emptied for SubscribeKvEvents!
            pulled = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert [e.event_id for e in pulled.events] == [1, 2]
            assert pulled.events[0].kind == pb.stats_pb2.KV_EVENT_KIND_ALL_CLEARED
            # Second pull sees only new events (cursor advanced).
            pulled2 = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert len(pulled2.events) == 0

            # Push subscriber starting from event_id=0 still observes both events!
            sub_call = ctl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(from_event_id=0)
            )
            first_batch = await asyncio.wait_for(sub_call.read(), timeout=2.0)
            assert [e.event_id for e in first_batch.events] == [1, 2]
            assert first_batch.events[0].kind == pb.stats_pb2.KV_EVENT_KIND_ALL_CLEARED
            sub_call.cancel()

    run_async(_run())


def test_admin_default_disabled_and_start_profile_output_dir_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AdminCapabilities default to all False even when llm has methods; start_profile.output_dir is sandboxed."""

    async def _run() -> None:
        # 1) Default EngineGrpcServer keeps all 7 AdminCapabilities False even when llm has admin methods.
        async with _control_client(FakeLLM(enable_admin=True), "m-default") as (
            s_default,
            ctl,
            _ch,
        ):
            _assert_all_admin_caps_false(s_default)
            await _assert_rpc_error(
                ctl.Admin(
                    pb.control_pb2.AdminRequest(start_profile=pb.control_pb2.StartProfileCommand())
                ),
                grpc.StatusCode.UNIMPLEMENTED,
            )

        # 2) profile opted in WITHOUT allowed_profile_dir: omitted output_dir succeeds, custom rejected.
        llm_no_root = FakeLLM(enable_admin=True)
        async with _control_client(
            llm_no_root,
            "m-prof-noroot",
            admin_capabilities={"profile": True},
            admin_api_key=_TEST_ADMIN_API_KEY,
        ) as (_s_no_root, ctl, _ch):
            r = await ctl.Admin(
                pb.control_pb2.AdminRequest(start_profile=pb.control_pb2.StartProfileCommand()),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert r.message == "ok"
            assert _last_admin_payload(llm_no_root)["output_dir"] is None

            for bad_dir in ("", "   ", str(tmp_path), "sub"):
                await _assert_rpc_error(
                    ctl.Admin(
                        pb.control_pb2.AdminRequest(
                            start_profile=pb.control_pb2.StartProfileCommand(output_dir=bad_dir)
                        ),
                        metadata=_TEST_ADMIN_METADATA,
                    ),
                    grpc.StatusCode.INVALID_ARGUMENT,
                )

        # 3) profile opted in via env + allowed_profile_dir via env: contained paths pass, traversal fails.
        root = tmp_path / "allowed_prof"
        root.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        link_escape = root / "escape_link"
        link_escape.symlink_to(outside)

        monkeypatch.setenv(
            "TLLM_ENGINE_GRPC_ADMIN_CAPABILITIES", "profile,memory_status,memory_report"
        )
        monkeypatch.setenv("TLLM_ENGINE_GRPC_ALLOWED_PROFILE_DIR", str(root))
        monkeypatch.setenv("TLLM_ENGINE_GRPC_ADMIN_API_KEY", _TEST_ADMIN_API_KEY)
        llm_env = FakeLLM(enable_admin=True)
        async with _control_client(llm_env, "m-prof-env") as (s_env, ctl, _ch):
            assert s_env.capabilities.admin.profile is True
            assert s_env.capabilities.admin.memory_status is True
            assert s_env.capabilities.admin.memory_report is True
            assert s_env.capabilities.admin.sleep_wakeup is False

            # Relative subdirectory under root is resolved and accepted.
            r = await ctl.Admin(
                pb.control_pb2.AdminRequest(
                    start_profile=pb.control_pb2.StartProfileCommand(output_dir="nested/trace")
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert r.message == "ok"
            assert _last_admin_payload(llm_env)["output_dir"] == str(
                (root / "nested" / "trace").resolve()
            )

            # Empty, whitespace, NUL, parent traversal, absolute escape, and symlink escape rejected.
            for bad_dir in (
                "",
                "   ",
                "good\x00bad",
                "../outside",
                str(outside),
                str(link_escape),
                "escape_link/sub",
            ):
                await _assert_rpc_error(
                    ctl.Admin(
                        pb.control_pb2.AdminRequest(
                            start_profile=pb.control_pb2.StartProfileCommand(output_dir=bad_dir)
                        ),
                        metadata=_TEST_ADMIN_METADATA,
                    ),
                    grpc.StatusCode.INVALID_ARGUMENT,
                )

    run_async(_run())


def test_enable_shm_defaults_by_loopback_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """enable_shm defaults True only on private 0700 unix: binds; False on TCP/loopback/abstract."""
    from tensorrt_llm.executor.grpc.server import _is_loopback_host

    for host, expected in (
        ("127.0.0.1", True),
        ("127.0.1.1", True),
        ("localhost", True),
        ("::1", True),
        ("[::1]", True),
        ("unix:///tmp/test.sock", True),
        ("unix-abstract:test", True),
        ("0.0.0.0", False),
        ("::", False),
        ("10.0.0.1", False),
    ):
        assert _is_loopback_host(host) is expected

    private_dir = tmp_path / "priv_shm"
    private_dir.mkdir(mode=0o700)
    os.chmod(private_dir, 0o700)
    private_unix_host = f"unix://{private_dir / 'engine.sock'}"
    abstract_host = f"unix-abstract:trtllm_shm_default_test_{os.getpid()}"

    async def _run() -> None:
        llm = FakeLLM()
        monkeypatch.delenv("TLLM_ENGINE_GRPC_ENABLE_SHM", raising=False)

        cases: list[tuple[str, str, str | None, bool | None, bool, bool]] = [
            # Loopback TCP defaults enable_shm=False (reachable by any local account).
            ("127.0.0.1", "m-shm-loop", None, None, False, False),
            ("0.0.0.0", "m-shm-any", None, None, False, False),
            # Private 0700 unix: bind defaults enable_shm=True without warning.
            (private_unix_host, "m-shm-unix-priv", None, None, True, False),
            # unix-abstract: has no filesystem permissions -> defaults False.
            (abstract_host, "m-shm-abstract", None, None, False, False),
            # Explicit enable_shm=True on loopback TCP enables SHM and logs startup warning.
            ("127.0.0.1", "m-shm-loop-explicit", None, True, True, True),
            # Env override enables SHM on non-private bind with startup warning.
            ("0.0.0.0", "m-shm-env", "true", None, True, True),
            # Explicit enable_shm=False overrides env=true.
            ("127.0.0.1", "m-shm-exp", "true", False, False, False),
        ]
        for host, model_name, env_val, explicit_shm, expected_shm, expect_warn in cases:
            caplog.clear()
            if env_val is None:
                monkeypatch.delenv("TLLM_ENGINE_GRPC_ENABLE_SHM", raising=False)
            else:
                monkeypatch.setenv("TLLM_ENGINE_GRPC_ENABLE_SHM", env_val)
            with caplog.at_level(logging.WARNING, logger="tensorrt_llm.executor.grpc.server"):
                if explicit_shm is not None:
                    server = EngineGrpcServer(
                        host,
                        0,
                        llm,
                        model_name,
                        enable_shm=explicit_shm,
                        server_impl="python",
                        health_check_interval_s=0,
                    )
                else:
                    server = EngineGrpcServer(
                        host,
                        0,
                        llm,
                        model_name,
                        server_impl="python",
                        health_check_interval_s=0,
                    )
            try:
                assert server.blob_store.enable_shm is expected_shm
                assert (
                    pb.common_pb2.TENSOR_DELIVERY_SHM in server.capabilities.tensor.deliveries
                ) is expected_shm
                shm_warns = [
                    rec.message
                    for rec in caplog.records
                    if "SHM tensor delivery enabled on non-private bind" in rec.message
                ]
                if expect_warn:
                    assert len(shm_warns) == 1, f"expected SHM warning for {model_name}"
                else:
                    assert shm_warns == [], f"unexpected SHM warning for {model_name}: {shm_warns}"
            finally:
                await server.stop()

    run_async(_run())


def test_admin_get_memory_report_overflow_to_blob(monkeypatch: pytest.MonkeyPatch) -> None:
    """Admin get_memory_report exceeding inline or outbound RPC limits spills to BlobStore."""

    async def _run() -> None:
        large_report = {
            "rank": 0,
            "allocated_bytes": 65536,
            "detail": "x" * 2048,
        }
        llm = FakeLLM(enable_admin=True, memory_reports=[large_report])
        async with _control_client(
            llm,
            "m-admin-blob",
            admin_capabilities={"memory_report": True},
            admin_api_key=_TEST_ADMIN_API_KEY,
        ) as (server, ctl, ch):
            # 1) Force inline threshold below the serialized report payload size.
            server._control._max_inline_memory_report_bytes = 1024
            blob_stub = grpc_stubs.BlobServiceStub(ch)

            resp = await ctl.Admin(
                pb.control_pb2.AdminRequest(
                    get_memory_report=pb.control_pb2.GetMemoryReportCommand()
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert resp.message == "ok"
            assert resp.WhichOneof("result") == "memory_report"
            mr = resp.memory_report
            assert len(mr.reports_json) == 0
            assert mr.HasField("blob")
            assert mr.blob.blob_id > 0
            assert mr.blob.size > 1024
            assert len(mr.blob.digest) == 32
            assert mr.blob_session_id > 0
            assert mr.blob_ttl_ms == server.blob_store.blob_ttl_ms

            chunks: list[bytes] = []
            async for ch_msg in blob_stub.FetchBlob(
                pb.control_pb2.FetchBlobRequest(
                    session_id=mr.blob_session_id,
                    blob_id=mr.blob.blob_id,
                )
            ):
                chunks.append(ch_msg.data)
            fetched = json.loads(b"".join(chunks).decode("utf-8"))
            assert fetched == [large_report]

            rel = await blob_stub.ReleaseBlobs(
                pb.control_pb2.ReleaseBlobsRequest(
                    session_id=mr.blob_session_id,
                    blob_ids=[mr.blob.blob_id],
                )
            )
            assert rel.released_count == 1

        # 2) Low grpc.max_send_message_length (64 KiB) with default 4 MiB private inline limit:
        #    small report stays inline, large report (~128 KiB) and direct MemoryReportInfo spill to blob.
        small_report = {"rank": 0, "detail": "ok"}
        huge_report = {"rank": 0, "detail": "y" * (128 * 1024)}
        llm_small_send = FakeLLM(enable_admin=True, memory_reports=[small_report])
        async with _control_client(
            llm_small_send,
            "m-admin-low-send",
            admin_capabilities={"memory_report": True},
            admin_api_key=_TEST_ADMIN_API_KEY,
            server_options=[("grpc.max_send_message_length", 64 * 1024)],
        ) as (_server_low, ctl_low, ch_low):
            blob_low = grpc_stubs.BlobServiceStub(ch_low)

            r_small = await ctl_low.Admin(
                pb.control_pb2.AdminRequest(
                    get_memory_report=pb.control_pb2.GetMemoryReportCommand()
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert len(r_small.memory_report.reports_json) == 1
            assert not r_small.memory_report.HasField("blob")

            llm_small_send._memory_reports = [huge_report]
            r_large = await ctl_low.Admin(
                pb.control_pb2.AdminRequest(
                    get_memory_report=pb.control_pb2.GetMemoryReportCommand()
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert len(r_large.memory_report.reports_json) == 0
            assert r_large.memory_report.HasField("blob")

            large_chunks: list[bytes] = []
            async for ch_msg in blob_low.FetchBlob(
                pb.control_pb2.FetchBlobRequest(
                    session_id=r_large.memory_report.blob_session_id,
                    blob_id=r_large.memory_report.blob.blob_id,
                )
            ):
                large_chunks.append(ch_msg.data)
            assert json.loads(b"".join(large_chunks).decode("utf-8")) == [huge_report]

            # Direct MemoryReportInfo returned by backend also spills when oversized.
            direct_proto = pb.control_pb2.MemoryReportInfo(
                reports_json=[json.dumps(huge_report, separators=(",", ":"))]
            )
            monkeypatch.setattr(llm_small_send, "get_memory_report", lambda: direct_proto)
            r_direct = await ctl_low.Admin(
                pb.control_pb2.AdminRequest(
                    get_memory_report=pb.control_pb2.GetMemoryReportCommand()
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert len(r_direct.memory_report.reports_json) == 0
            assert r_direct.memory_report.HasField("blob")

    run_async(_run())


def test_get_transceiver_state_strict_no_disaggregated_params_json_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GetTransceiverState uses get_data_transceiver_state, never JSON disaggregated_params, and rejects non-bytes."""

    async def _run() -> None:
        # 1) When only get_disaggregated_params exists (no get_data_transceiver_state / get_transceiver_state),
        #    GetTransceiverState must return UNIMPLEMENTED instead of JSON-encoding disaggregated params.
        llm_missing = FakeLLM(disagg_backend="nixl")
        monkeypatch.setattr(llm_missing, "get_data_transceiver_state", None)
        monkeypatch.setattr(llm_missing._executor, "get_data_transceiver_state", None)
        monkeypatch.setattr(
            llm_missing._executor,
            "get_disaggregated_params",
            lambda: {
                "ctx_info_endpoint": "tcp://127.0.0.1:9900",
                "ctx_dp_rank": 0,
            },
            raising=False,
        )
        async with _control_client(llm_missing, "m-tr-none") as (_s1, ctl, _ch):
            await _assert_rpc_error(
                ctl.GetTransceiverState(pb.control_pb2.GetTransceiverStateRequest()),
                grpc.StatusCode.UNIMPLEMENTED,
            )

        # 2) Executor-level get_data_transceiver_state takes precedence over legacy get_transceiver_state.
        llm_exec = FakeLLM(disagg_backend="nixl")
        monkeypatch.setattr(llm_exec, "get_data_transceiver_state", None)
        llm_exec._executor._transceiver_state = b"\x01\x02\x03\x04"
        monkeypatch.setattr(
            llm_exec._executor, "get_transceiver_state", lambda: b"\xff\xff", raising=False
        )
        async with _control_client(llm_exec, "m-tr-exec") as (_s2, ctl, _ch):
            tr = await ctl.GetTransceiverState(pb.control_pb2.GetTransceiverStateRequest())
            assert tr.state == b"\x01\x02\x03\x04"

        # 3) Non-bytes return from get_data_transceiver_state aborts INTERNAL instead of silently stringifying.
        llm_bad = FakeLLM(disagg_backend="nixl")
        monkeypatch.setattr(llm_bad, "get_data_transceiver_state", lambda: {"not": "bytes"})
        async with _control_client(llm_bad, "m-tr-bad") as (_s3, ctl, _ch):
            await _assert_rpc_error(
                ctl.GetTransceiverState(pb.control_pb2.GetTransceiverStateRequest()),
                grpc.StatusCode.INTERNAL,
            )

    run_async(_run())


def test_admin_release_resume_collective_rpc_resource_governor_and_executor_sleep_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admin routes sleep/wakeup, collective_rpc, resource_governor_queue, and non-None executor sleep tags."""

    async def _run() -> None:
        # 1) AsyncLLM-style async release/resume + collective_rpc fallback for update_weights/reset_prefix_cache
        #    + resource_governor_queue fallback for truncate_kv (with bounds validation).
        llm_async = FakeAsyncLLM(enable_admin=True)
        # Drop direct helpers so Admin exercises collective_rpc & resource_governor_queue paths.
        del llm_async.update_weights
        del llm_async.reset_prefix_cache
        del llm_async.truncate_kv_cache

        class _FakeTruncateReq:
            def __init__(self, messages_to_retain: list[int], messages: list[int]) -> None:
                self.messages_to_retain = messages_to_retain
                self.messages = messages

        fake_exec_pkg = types.ModuleType("tensorrt_llm.executor")
        fake_exec_req = types.ModuleType("tensorrt_llm.executor.request")
        setattr(fake_exec_req, "TruncateKVCacheRequest", _FakeTruncateReq)
        setattr(fake_exec_pkg, "request", fake_exec_req)
        monkeypatch.setitem(sys.modules, "tensorrt_llm.executor", fake_exec_pkg)
        monkeypatch.setitem(sys.modules, "tensorrt_llm.executor.request", fake_exec_req)

        async with _control_client(
            llm_async,
            "m-admin-async",
            admin_capabilities={
                "sleep_wakeup": True,
                "update_weights": True,
                "reset_prefix_cache": True,
                "truncate_kv": True,
                "memory_status": True,
            },
            admin_api_key=_TEST_ADMIN_API_KEY,
        ) as (s1, ctl, _ch):
            assert s1.capabilities.admin.sleep_wakeup is True
            assert s1.capabilities.admin.update_weights is True
            assert s1.capabilities.admin.reset_prefix_cache is True
            assert s1.capabilities.admin.truncate_kv is True

            # Omitted tags on sleep/wakeup pass None to LLM.release/resume.
            r = await ctl.Admin(
                pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand()),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert r.message == "ok"
            ms = await ctl.Admin(
                pb.control_pb2.AdminRequest(
                    get_memory_status=pb.control_pb2.GetMemoryStatusCommand()
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert ms.memory_status.state == pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED
            assert set(ms.memory_status.parked_tags) == {"kv_cache", "model"}

            r = await ctl.Admin(
                pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand()),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert r.message == "ok"
            ms2 = await ctl.Admin(
                pb.control_pb2.AdminRequest(
                    get_memory_status=pb.control_pb2.GetMemoryStatusCommand()
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert ms2.memory_status.state == pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING

            # collective_rpc dispatch for update_weights (finalize=True passes None) & reset_prefix_cache.
            await ctl.Admin(
                pb.control_pb2.AdminRequest(
                    update_weights=pb.control_pb2.UpdateWeightsCommand(finalize=True)
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            await ctl.Admin(
                pb.control_pb2.AdminRequest(
                    reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert [m for m, _, _ in llm_async._executor.collective_rpc_calls] == [
                "update_weights",
                "reset_prefix_cache",
            ]
            assert llm_async._executor.collective_rpc_calls[0][1] == (None,)

            # resource_governor_queue dispatch for truncate_kv + out-of-range keep rejection.
            await _assert_rpc_error(
                ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        truncate_kv=pb.control_pb2.TruncateKvCommand(
                            entries=[
                                pb.control_pb2.TruncateKvEntry(
                                    prefix_tokens=[10, 20], num_tokens_to_keep=3
                                )
                            ]
                        )
                    ),
                    metadata=_TEST_ADMIN_METADATA,
                ),
                grpc.StatusCode.INVALID_ARGUMENT,
            )

            await ctl.Admin(
                pb.control_pb2.AdminRequest(
                    truncate_kv=pb.control_pb2.TruncateKvCommand(
                        entries=[
                            pb.control_pb2.TruncateKvEntry(
                                prefix_tokens=[10, 20, 30, 40], num_tokens_to_keep=2
                            )
                        ]
                    )
                ),
                metadata=_TEST_ADMIN_METADATA,
            )
            rg_q = llm_async._executor.resource_governor_queue
            assert rg_q is not None
            assert len(rg_q.received) == 1
            enqueued = rg_q.received[0]
            assert isinstance(enqueued, _FakeTruncateReq)
            assert enqueued.messages_to_retain == [10, 20]
            assert enqueued.messages == [10, 20, 30, 40]

        # 2) Low-level executor.sleep(tags)/wakeup(tags) must receive a non-None tag list when tags are empty.
        llm_exec_sleep = FakeLLM(enable_admin=True)
        del llm_exec_sleep.release
        del llm_exec_sleep.resume
        seen_sleep_tags: list[object] = []
        seen_wakeup_tags: list[object] = []

        def _strict_sleep(tags: list[str]) -> None:
            if tags is None or not isinstance(tags, list) or not tags:
                raise TypeError("executor.sleep requires non-empty list[str] tags")
            seen_sleep_tags.append(list(tags))
            llm_exec_sleep._memory_state = "parked"
            llm_exec_sleep._parked_tags = ["kv_cache"]

        def _strict_wakeup(tags: list[str]) -> None:
            if tags is None or not isinstance(tags, list) or not tags:
                raise TypeError("executor.wakeup requires non-empty list[str] tags")
            seen_wakeup_tags.append(list(tags))
            llm_exec_sleep._memory_state = "running"
            llm_exec_sleep._parked_tags = []

        monkeypatch.setattr(llm_exec_sleep._executor, "sleep", _strict_sleep, raising=False)
        monkeypatch.setattr(llm_exec_sleep._executor, "wakeup", _strict_wakeup, raising=False)

        async with _control_client(
            llm_exec_sleep,
            "m-admin-exec-sleep",
            admin_capabilities={"sleep_wakeup": True, "memory_status": True},
            admin_api_key=_TEST_ADMIN_API_KEY,
        ) as (_s2, ctl, _ch):
            r1 = await ctl.Admin(
                pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand()),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert r1.message == "ok"
            assert len(seen_sleep_tags) == 1
            assert isinstance(seen_sleep_tags[0], list) and len(seen_sleep_tags[0]) > 0

            # Wakeup with empty tags queries parked_tags from get_memory_status (["kv_cache"]).
            r2 = await ctl.Admin(
                pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand()),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert r2.message == "ok"
            assert seen_wakeup_tags == [["kv_cache"]]

    run_async(_run())


def test_dynamic_rendezvous_ticket_populates_ctx_instance_id_and_transfer_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GetInfo serves SessionServiceServicer.current_capabilities() rendezvous without duplicate polling."""

    async def _run() -> None:
        llm = FakeLLM(disagg_backend="nixl")
        ready = False
        calls = 0

        def _get_disagg_params() -> dict[str, object]:
            nonlocal calls
            calls += 1
            if not ready:
                raise RuntimeError("transceiver not ready yet")
            return {
                "ctx_info_endpoint": ["tcp://10.0.0.1:9500", "tcp://10.0.0.1:9501"],
                "ctx_dp_rank": 3,
            }

        monkeypatch.setattr(
            llm._executor, "get_disaggregated_params", _get_disagg_params, raising=False
        )
        async with _control_client(llm, "m-rdv", instance_id="ctx-late-01") as (server, ctl, _ch):
            info_before = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
            assert len(info_before.capabilities.disagg.rendezvous) == 0

            # Let the first background refresh finish its transient failure, then turn ready=True
            # and trigger another GetInfo which schedules SessionServiceServicer's single-flight
            # refresh without ControlServiceServicer making a separate get_disaggregated_params call.
            for _ in range(20):
                if server.session_servicer._rendezvous_refresh_task is None:
                    break
                await asyncio.sleep(0.01)

            ready = True
            rdv: list[object] = []
            for _ in range(40):
                info_after = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
                rdv = list(info_after.capabilities.disagg.rendezvous)
                if rdv:
                    break
                await asyncio.sleep(0.02)

            assert len(rdv) == 2
            for idx, ep in enumerate(("tcp://10.0.0.1:9500", "tcp://10.0.0.1:9501")):
                assert rdv[idx].ctx_instance_id == "ctx-late-01"
                assert rdv[idx].transfer_backend == "nixl"
                assert rdv[idx].endpoint == ep
                assert rdv[idx].attention_dp_rank == 3

            # Subsequent GetInfo calls must not re-poll get_disaggregated_params once resolved.
            calls_after_resolve = calls
            await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
            assert calls == calls_after_resolve

    run_async(_run())


def test_subscribe_kv_events_live_tail_empty_truncated_batch_and_zero_event_id() -> None:
    """SubscribeKvEvents: live tail on unset cursor, empty truncated batch, event_id=0 preserved."""

    async def _run() -> None:
        llm = FakeLLM(kv_events_enabled=True)
        async with _control_client(llm, "m-kv-live") as (server, ctl, _ch):
            # Publish native 0-based event_id=0 and event_id=1 before subscribing.
            await server.control_servicer.publish_kv_events(
                [
                    {
                        "event_id": 0,
                        "data": {"type": "created", "num_blocks_per_cache_level": [64]},
                    },
                    {"event_id": 1, "data": {"type": "removed", "block_hashes": [7]}},
                ]
            )

            # 1) GetKvEvents preserves native event_id=0.
            pulled = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert [e.event_id for e in pulled.events] == [0, 1]
            assert pulled.truncated is False

            # 2) SubscribeKvEvents with unset from_event_id must NOT replay historical events 0/1
            #    and must NOT emit spurious truncated=True even after a prior truncation epoch.
            await server.control_servicer.publish_kv_events([], truncated=True)
            live_stream = ctl.SubscribeKvEvents(pb.control_pb2.SubscribeKvEventsRequest())
            first_read_task = asyncio.create_task(live_stream.read())

            # Verify nothing is immediately replayed before a new live event arrives.
            await asyncio.sleep(0.15)
            assert not first_read_task.done()

            # Push a live event -> delivered with truncated=False.
            await server.control_servicer.publish_kv_events(
                [{"event_id": 2, "data": {"type": "removed", "block_hashes": [8]}}]
            )
            live_batch = await asyncio.wait_for(first_read_task, timeout=2.0)
            assert [e.event_id for e in live_batch.events] == [2]
            assert live_batch.truncated is False

            # 3) Explicit backend truncation with empty events list yields immediately with truncated=True.
            await server.control_servicer.publish_kv_events([], truncated=True)
            trunc_batch = await asyncio.wait_for(live_stream.read(), timeout=2.0)
            assert len(trunc_batch.events) == 0
            assert trunc_batch.truncated is True

            # Subsequent normal event after truncation delivers with truncated=False.
            await server.control_servicer.publish_kv_events(
                [{"event_id": 3, "data": {"type": "removed", "block_hashes": [9]}}]
            )
            post_batch = await asyncio.wait_for(live_stream.read(), timeout=2.0)
            assert [e.event_id for e in post_batch.events] == [3]
            assert post_batch.truncated is False
            live_stream.cancel()

            # 4) Explicit from_event_id=0 resumes strictly after 0 (receives 1, 2, 3)
            # without losing event_id=0 semantics.
            resumed = ctl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(from_event_id=0)
            )
            r_batch = await asyncio.wait_for(resumed.read(), timeout=2.0)
            assert [e.event_id for e in r_batch.events] == [1, 2, 3]
            resumed.cancel()

    run_async(_run())


def test_convert_kv_event_json_str_native_object_and_mm_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_convert_kv_event handles JSON strings, native serializer objects, event_id=0, and mm_keys uuid vs hex digest."""
    # 1) JSON string input with event_id=0 and uuid-only vs 64-char hex digest mm_keys.
    digest_hex = "ab" * 32
    raw_json = json.dumps(
        {
            "event_id": 0,
            "window_size": 128,
            "layer_group_id": 2,
            "attention_dp_rank": 1,
            "hash_algo": "v2_sha256_64",
            "data": {
                "type": "stored",
                "parent_hash": 42,
                "blocks": [
                    {
                        "block_hash": 1001,
                        "cache_level": 0,
                        "priority": 50,
                        "lora_id": 9,
                        "cache_salt": "salt-a",
                        "tokens": [{"token_id": 5, "token_extra_id": 3}, 6],
                        "mm_keys": [
                            {"hash": "img-uuid-only", "start_offset": 0},
                            {"hash": digest_hex, "start_offset": 4},
                            {"hash": digest_hex, "uuid": "img-both", "start_offset": 8},
                        ],
                    }
                ],
            },
        }
    )
    ev = _convert_kv_event(raw_json, fallback_id=99)
    assert ev.event_id == 0
    assert ev.window_size == 128
    assert ev.layer_group == 2
    assert ev.dp_rank == 1
    assert ev.hash_algo == "v2_sha256_64"
    assert ev.kind == pb.stats_pb2.KV_EVENT_KIND_STORED
    assert ev.stored.parent_hash == 42
    blk = ev.stored.blocks[0]
    assert blk.block_hash == 1001
    assert blk.lora_id == 9
    assert blk.cache_salt == "salt-a"
    assert [(t.token_id, t.token_extra_id) for t in blk.tokens] == [(5, 3), (6, 0)]
    # uuid-only mm_key moved non-hex hash into uuid and left hash empty.
    assert blk.mm_keys[0].hash == b""
    assert blk.mm_keys[0].HasField("uuid")
    assert blk.mm_keys[0].uuid == "img-uuid-only"
    # 64-char hex digest decoded into 32 bytes without uuid.
    assert blk.mm_keys[1].hash == bytes.fromhex(digest_hex)
    assert not blk.mm_keys[1].HasField("uuid")
    # Both digest and uuid preserved.
    assert blk.mm_keys[2].hash == bytes.fromhex(digest_hex)
    assert blk.mm_keys[2].uuid == "img-both"

    # 2) Invalid JSON string raises ValueError so callers can quarantine malformed events cleanly.
    with pytest.raises(ValueError, match="invalid KV event JSON"):
        _convert_kv_event("{not-valid-json", fallback_id=77)

    # 3) Native KVCacheEvent-like object serialized via tensorrt_llm._utils.KVCacheEventSerializer.
    # Real KVCacheEventSerializer.to_json_str returns a dict; test both dict and str returns.
    class _FakeNativeKvEvent:
        def __init__(self, event_id: int = 0) -> None:
            self.event_id = event_id
            self.data = "native-payload"

    def _updated_payload(
        obj: object, block_hash: int, level_pair: tuple[int, int], prio_pair: tuple[int, int]
    ) -> dict[str, object]:
        return {
            "event_id": getattr(obj, "event_id"),
            "window_size": 0,
            "data": {
                "type": "updated",
                "block_hash": block_hash,
                "cache_level": {"old_value": level_pair[0], "new_value": level_pair[1]},
                "priority": {"old_value": prio_pair[0], "new_value": prio_pair[1]},
            },
        }

    class _FakeDictSerializer:
        @staticmethod
        def to_json_str(obj: object) -> dict[str, object]:
            return _updated_payload(obj, 555, (0, 1), (35, 80))

    class _FakeStrSerializer:
        @staticmethod
        def to_json_str(obj: object) -> str:
            return json.dumps(_updated_payload(obj, 666, (1, 2), (40, 90)))

    fake_utils = types.ModuleType("tensorrt_llm._utils")
    monkeypatch.setitem(sys.modules, "tensorrt_llm._utils", fake_utils)

    for serializer, ev_id, fallback_id, exp_hash, exp_lvl, exp_prio in (
        (_FakeDictSerializer, 0, 88, 555, (0, 1), (35, 80)),
        (_FakeStrSerializer, 7, 89, 666, (1, 2), (40, 90)),
    ):
        setattr(fake_utils, "KVCacheEventSerializer", serializer)
        ev_native = _convert_kv_event(_FakeNativeKvEvent(ev_id), fallback_id=fallback_id)
        assert ev_native.event_id == ev_id
        assert ev_native.kind == pb.stats_pb2.KV_EVENT_KIND_UPDATED
        assert ev_native.updated.block_hash == exp_hash
        assert (
            ev_native.updated.cache_level.old_value,
            ev_native.updated.cache_level.new_value,
        ) == exp_lvl
        assert (
            ev_native.updated.priority.old_value,
            ev_native.updated.priority.new_value,
        ) == exp_prio


def test_convert_iteration_stat_full_fields_and_none_optional_timing_keys() -> None:
    """_convert_iteration_stat maps all native fields and ignores None timing/rank keys without crashing."""
    raw_full = {
        "iter": 42,
        "timestamp": "12-07-2026 10:11:12.345678",
        "iterLatencyMS": 5.25,
        "newActiveRequestsQueueLatencyMS": 1.75,
        "numNewActiveRequests": 2,
        "numActiveRequests": 4,
        "numQueuedRequests": 3,
        "numCompletedRequests": 1,
        "maxNumActiveRequests": 16,
        "maxBatchSizeStatic": 32,
        "maxBatchSizeTunerRecommended": 24,
        "maxBatchSizeRuntime": 16,
        "maxNumTokensStatic": 8192,
        "maxNumTokensTunerRecommended": 4096,
        "maxNumTokensRuntime": 2048,
        "gpuMemUsage": 1000000,
        "cpuMemUsage": 200000,
        "pinnedMemUsage": 50000,
        "kvCacheStats": {
            "maxNumBlocks": 512,
            "freeNumBlocks": 400,
            "usedNumBlocks": 112,
            "tokensPerBlock": 32,
            "allocTotalBlocks": 120,
            "allocNewBlocks": 80,
            "reusedBlocks": 40,
            "missedBlocks": 10,
            "cacheHitRate": 0.8,
        },
        "crossKvCacheStats": {"maxNumBlocks": 64, "usedNumBlocks": 12},
        "staticBatchingStats": {
            "numScheduledRequests": 4,
            "numContextRequests": 1,
            "numCtxTokens": 128,
            "numGenTokens": 3,
            "emptyGenSlots": 2,
        },
        "inflightBatchingStats": {
            "numScheduledRequests": 4,
            "numContextRequests": 1,
            "numGenRequests": 3,
            "numPausedRequests": 1,
            "numCtxTokens": 128,
            "microBatchId": 2,
            "avgNumDecodedTokensPerIter": 1.5,
            "numCtxKvTokens": 64,
            "numGenKvTokens": 256,
            "numQueuedContextRequests": 2,
            "numQueuedCtxTokens": 300,
            "numQueuedGenRequests": 1,
            "numQueuedGenKvTokens": 100,
            "numPausedKvTokens": 50,
        },
        "specDecodingStats": {
            "numDraftTokens": 12,
            "numAcceptedTokens": 9,
            "numRequestsWithDraftTokens": 3,
            "acceptanceLength": 3.0,
            "iterLatencyMS": 1.1,
            "draftOverhead": 0.2,
        },
        "hostStepTimeMS": 0.75,
        "prevDeviceStepTimeMS": 2.5,
        "gpuForwardTimeMS": 3.25,
        "attentionDpRank": 1,
        "schedulerMode": "non_overlap",
        "kvCacheStorageStats": {"tier0": 112},
        "iterDiskPrefetchBlocks": 4,
        "requestStats": [
            {
                "id": 99,
                "stage": "context_in_progress",
                "contextPrefillPosition": 64,
                "numGeneratedTokens": 7,
                "avgDecodedTokensPerIter": 1.25,
                "scheduled": True,
                "paused": False,
                "allocTotalBlocksPerRequest": 10,
                "allocNewBlocksPerRequest": 6,
                "reusedBlocksPerRequest": 4,
                "missedBlocksPerRequest": 1,
                "kvCacheHitRatePerRequest": 0.8,
                "disServingStats": {"kvCacheTransferMS": 2.2, "kvCacheSize": 65536},
            }
        ],
    }
    msg = _convert_iteration_stat(raw_full)
    assert msg.iter == 42
    assert msg.timestamp_ns == 0
    assert msg.wall_time_unix_ms > 0
    assert msg.iter_latency_ms == pytest.approx(5.25)
    assert msg.new_active_requests_queue_latency_ms == pytest.approx(1.75)
    assert msg.num_new_active_requests == 2
    assert msg.num_active_requests == 4
    assert msg.num_queued_requests == 3
    assert msg.num_completed_requests == 1
    assert msg.max_num_active_requests == 16
    assert msg.max_batch_size_static == 32
    assert msg.max_batch_size_tuner_recommended == 24
    assert msg.max_batch_size_runtime == 16
    assert msg.max_num_tokens_static == 8192
    assert msg.max_num_tokens_tuner_recommended == 4096
    assert msg.max_num_tokens_runtime == 2048
    assert msg.gpu_mem_usage_bytes == 1000000
    assert msg.cpu_mem_usage_bytes == 200000
    assert msg.pinned_mem_usage_bytes == 50000
    assert msg.kv.used_num_blocks == 112
    assert msg.kv.cache_hit_rate == pytest.approx(0.8)
    assert msg.cross_kv.max_num_blocks == 64
    assert msg.static_batching.empty_gen_slots == 2
    assert msg.inflight_batching.num_paused_kv_tokens == 50
    assert msg.inflight_batching.avg_num_decoded_tokens_per_iter == pytest.approx(1.5)
    assert msg.spec_decoding.num_draft_tokens == 12
    assert msg.spec_decoding.draft_overhead == pytest.approx(0.2)
    assert msg.HasField("host_step_ms") and msg.host_step_ms == pytest.approx(0.75)
    assert msg.HasField("prev_device_step_ms") and msg.prev_device_step_ms == pytest.approx(2.5)
    assert msg.HasField("gpu_forward_ms") and msg.gpu_forward_ms == pytest.approx(3.25)
    assert msg.HasField("rank") and msg.rank == 1
    assert msg.scheduler_mode == pb.stats_pb2.SCHEDULER_MODE_NON_OVERLAP
    assert len(msg.request_stats) == 1
    rs = msg.request_stats[0]
    assert rs.engine_request_id == 99
    assert rs.stage == pb.stats_pb2.REQUEST_STAGE_CONTEXT_IN_PROGRESS
    assert rs.context_prefill_position == 64
    assert rs.scheduled is True
    assert rs.alloc_total_blocks == 10
    assert rs.dis_serving.kv_transfer_ms == pytest.approx(2.2)
    assert rs.dis_serving.kv_size_bytes == 65536
    assert msg.HasField("kv_iter_stats_json")
    kv_extra = json.loads(msg.kv_iter_stats_json.decode("utf-8"))
    assert kv_extra == {"iterDiskPrefetchBlocks": 4, "kvCacheStorageStats": {"tier0": 112}}

    # Explicit None values for optional timing/rank fields must leave proto optional fields unset.
    msg_nones = _convert_iteration_stat(
        {
            "iter": 43,
            "hostStepTimeMS": None,
            "prevDeviceStepTimeMS": None,
            "gpuForwardTimeMS": None,
            "attentionDpRank": None,
            "iterLatencyMS": None,
        }
    )
    assert msg_nones.iter == 43
    assert not msg_nones.HasField("host_step_ms")
    assert not msg_nones.HasField("prev_device_step_ms")
    assert not msg_nones.HasField("gpu_forward_ms")
    assert not msg_nones.HasField("rank")
    assert msg_nones.iter_latency_ms == 0.0
    assert msg_nones.timestamp_ns == 0

    # Explicit producer timestamp_ns is preserved verbatim.
    msg_explicit_ts = _convert_iteration_stat({"iter": 44, "timestamp_ns": 1234567890})
    assert msg_explicit_ts.timestamp_ns == 1234567890


def test_get_load_unset_timestamp_per_dp_rank_adp_gating_and_rank_running_sum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GetLoad omits missing timestamps, gates per_dp_rank on ADP, and sums rank runningRequests."""

    async def _run() -> None:
        # 1) Attention DP disabled: per_dp_rank must stay empty even if snapshot contains ranks;
        #    missing timestampUnixNanos leaves sampled_at_unix_nanos unset.
        llm_no_adp = FakeLLM(enable_attention_dp=False)
        monkeypatch.setattr(
            llm_no_adp._executor,
            "get_kv_cache_load",
            lambda: {
                "runningRequests": 5,
                "queuedRequests": 1,
                "usedKvBlocks": 20,
                "totalKvBlocks": 100,
                "ranks": [
                    {"rank": 0, "runningRequests": 2},
                    {"rank": 1, "runningRequests": 3},
                ],
            },
        )
        async with _control_client(llm_no_adp, "m-load-noadp") as (_s1, ctl, _ch):
            load = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
            assert not load.HasField("sampled_at_unix_nanos")
            assert len(load.per_dp_rank) == 0
            assert load.running_requests == 5

        # 2) Attention DP enabled without top-level runningRequests or timestamps:
        #    running_requests sums ranks[].runningRequests and per_dp_rank timestamps stay unset.
        llm_adp = FakeLLM(enable_attention_dp=True, tp=2)
        monkeypatch.setattr(
            llm_adp._executor,
            "get_kv_cache_load",
            lambda: {
                "usedKvBlocks": 50,
                "totalKvBlocks": 512,
                "ranks": [
                    {"rank": 0, "runningRequests": 3, "queuedRequests": 1},
                    {"rank": 1, "runningRequests": 4, "queuedRequests": 0},
                ],
            },
        )
        async with _control_client(llm_adp, "m-load-adp") as (_s2, ctl, _ch):
            load = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
            assert not load.HasField("sampled_at_unix_nanos")
            assert load.running_requests == 7
            assert len(load.per_dp_rank) == 2
            assert not load.per_dp_rank[0].HasField("sampled_at_unix_nanos")
            assert not load.per_dp_rank[1].HasField("sampled_at_unix_nanos")

    run_async(_run())


def test_get_info_nested_startup_metrics_and_non_numeric_filtering() -> None:
    """GetInfo flattens nested startup_metrics, converts _seconds -> _ms, and skips non-numeric."""

    async def _run() -> None:
        llm = FakeLLM(
            startup_metrics={
                "stage_a": {
                    "load_seconds": 1.25,
                    "sub": {"compile_seconds": 0.5, "label": "ok", "flag": True},
                    "nan_val": float("nan"),
                    "inf_val": float("inf"),
                },
                "flat_ms": 12.5,
            }
        )
        async with _control_client(
            llm,
            "m-startup",
            startup_metrics_ms={"host_init_ms": 9.0},
        ) as (_server, ctl, _ch):
            info = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
            sm = dict(info.server.startup_metrics_ms)
            assert sm["host_init_ms"] == pytest.approx(9.0)
            assert sm["stage_a.load_ms"] == pytest.approx(1250.0)
            assert sm["stage_a.sub.compile_ms"] == pytest.approx(500.0)
            assert sm["flat_ms"] == pytest.approx(12.5)
            assert "stage_a.sub.label" not in sm
            assert "stage_a.sub.flag" not in sm
            assert "stage_a.nan_val" not in sm
            assert "stage_a.inf_val" not in sm

    run_async(_run())


def test_execute_probe_beam_search_result_error_and_cancellation() -> None:
    """_execute_probe sets beam params when max_beam_width>1, detects FakeResult.error, and aborts handle on cancel."""

    async def _run() -> None:
        # 1) Beam-search engine: probe passes use_beam_search=True, best_of=max_beam_width, n=1.
        llm_beam = FakeLLM(max_beam_width=4)
        async with _control_client(llm_beam, "m-probe-beam") as (_s_beam, ctl, _ch):
            h = await ctl.Health(pb.control_pb2.HealthRequest(probe=True))
            assert h.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert any(c.name == "inference_probe" and c.ok for c in h.checks)
            assert len(llm_beam.submitted_calls) == 1
            sp = llm_beam.submitted_calls[0]["sampling_params"]
            assert getattr(sp, "use_beam_search", False) is True
            assert getattr(sp, "best_of", None) == 4
            assert getattr(sp, "n", None) == 1
            assert getattr(sp, "max_tokens", None) == 1

        # 2) Result with non-empty error marks inference_probe ok=False (DEGRADED) and aborts handle.
        llm_err = FakeLLM()
        created_handles: list[FakeRequestHandle] = []

        def _err_handler(_inputs: object, **_kwargs: object) -> FakeRequestHandle:
            hdl = FakeRequestHandle([FakeResult(finished=True, error="cuda oom")])
            created_handles.append(hdl)
            return hdl

        llm_err.custom_handler = _err_handler
        async with _control_client(llm_err, "m-probe-err") as (_s_err, ctl, _ch):
            h = await ctl.Health(pb.control_pb2.HealthRequest(probe=True))
            assert h.state == pb.control_pb2.HEALTH_STATE_DEGRADED
            probe_items = [c for c in h.checks if c.name == "inference_probe"]
            assert len(probe_items) == 1
            assert probe_items[0].ok is False
            assert "cuda oom" in probe_items[0].message
            assert len(created_handles) == 1
            assert created_handles[0].aborted is True

        # 3) Cancelling _execute_probe aborts the in-flight probe handle and re-raises CancelledError.
        llm_cancel = FakeLLM()
        gate = asyncio.Event()
        entered = asyncio.Event()
        cancel_handles: list[FakeRequestHandle] = []

        def _slow_handler(_inputs: object, **_kwargs: object) -> FakeRequestHandle:
            hdl = FakeRequestHandle([FakeResult(finished=True)], gate=gate)
            cancel_handles.append(hdl)
            entered.set()
            return hdl

        llm_cancel.custom_handler = _slow_handler
        try:
            async with running_server(llm_cancel, "m-probe-cancel") as s_cancel:
                probe_task = asyncio.create_task(s_cancel.control_servicer._execute_probe())
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                await asyncio.sleep(0.02)
                probe_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await probe_task
                assert len(cancel_handles) == 1
                assert cancel_handles[0].aborted is True
        finally:
            gate.set()

        # 4) Iterator-only handles (no aresult) fail on EOF before finished=True and pass on finished=True.
        class _IterOnlyHandle:
            def __init__(self, results: list[FakeResult]) -> None:
                self._results = list(results)
                self.aborted = False

            def abort(self) -> None:
                self.aborted = True

            def __aiter__(self) -> AsyncIterator[FakeResult]:
                return self._gen()

            async def _gen(self) -> AsyncIterator[FakeResult]:
                for item in self._results:
                    yield item

        for results, expect_ok in (
            ([], False),
            ([FakeResult(finished=False)], False),
            ([FakeResult(finished=False), FakeResult(finished=True)], True),
        ):
            llm_iter = FakeLLM()
            iter_handles: list[_IterOnlyHandle] = []

            def _make_iter_handle(
                _inputs: object, _res: list[FakeResult] = results, **_kwargs: object
            ) -> _IterOnlyHandle:
                h = _IterOnlyHandle(_res)
                iter_handles.append(h)
                return h

            llm_iter.custom_handler = _make_iter_handle
            async with _control_client(llm_iter, "m-probe-iter") as (_s_iter, ctl, _ch):
                h = await ctl.Health(pb.control_pb2.HealthRequest(probe=True))
                probe_items = [c for c in h.checks if c.name == "inference_probe"]
                assert len(probe_items) == 1
                assert probe_items[0].ok is expect_ok
                assert h.state == (
                    pb.control_pb2.HEALTH_STATE_SERVING
                    if expect_ok
                    else pb.control_pb2.HEALTH_STATE_DEGRADED
                )
                assert iter_handles[0].aborted is (not expect_ok)

    run_async(_run())


def test_get_iteration_stats_poll_serialization_and_session_push_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GetIterationStats serializes concurrent polls and forwards items to subscribed session."""

    async def _run() -> None:
        llm = FakeLLM()
        active_polls = 0
        max_concurrent_polls = 0
        batches = [
            [{"iter": 1, "iterLatencyMS": 1.0}, {"iter": 2, "iterLatencyMS": 2.0}],
            [{"iter": 3, "iterLatencyMS": 3.0}],
        ]

        async def _slow_get_stats(_timeout: float = 0) -> list[dict[str, object]]:
            nonlocal active_polls, max_concurrent_polls
            active_polls += 1
            max_concurrent_polls = max(max_concurrent_polls, active_polls)
            try:
                await asyncio.sleep(0.05)
                return batches.pop(0) if batches else []
            finally:
                active_polls -= 1

        monkeypatch.setattr(llm, "get_stats", _slow_get_stats)
        async with _control_client(llm, "m-iter-lock") as (_server, ctl, ch):
            sess_stub = grpc_stubs.SessionServiceStub(ch)

            # Open a session subscribed to iteration stats pushes.
            stream = await _open_iter_stats_session(sess_stub, "iter-sub")

            # Fire two concurrent GetIterationStats RPCs -> polls must serialize (max_concurrent == 1).
            r1, r2 = await asyncio.gather(
                ctl.GetIterationStats(pb.control_pb2.GetIterationStatsRequest()),
                ctl.GetIterationStats(pb.control_pb2.GetIterationStatsRequest()),
            )
            assert max_concurrent_polls == 1
            all_seen_lens = sorted([len(r1.stats), len(r2.stats)])
            assert all_seen_lens[0] >= 2
            assert all_seen_lens[1] == 3
            full_resp = r2 if len(r2.stats) == 3 else r1
            assert [s.iter for s in full_resp.stats] == [1, 2, 3]

            # Subscribed session must receive the forwarded IterationStats pushes in order.
            pushed_iters: list[int] = []
            while len(pushed_iters) < 3:
                msg = await asyncio.wait_for(stream.read(), timeout=2.0)
                if msg.WhichOneof("payload") == "iteration_stats":
                    pushed_iters.append(int(msg.iteration_stats.iter))
            assert pushed_iters == [1, 2, 3]
            stream.cancel()

    run_async(_run())


def test_engine_health_monitor_timeout_single_flight_and_cached_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EngineGrpcServer._check_engine_health times out wedged checks, avoids overlap, and bounds Control.Health."""
    import tensorrt_llm.executor.grpc.server as server_mod

    async def _run() -> None:
        release_evt = threading.Event()
        calls = 0

        def _wedged_health() -> bool:
            nonlocal calls
            calls += 1
            release_evt.wait(timeout=5.0)
            return True

        llm = FakeLLM()
        monkeypatch.setattr(llm, "_check_health", _wedged_health)
        monkeypatch.setattr(server_mod, "_HEALTH_CHECK_TIMEOUT_SECONDS", 0.05)

        try:
            async with _control_client(llm, "m-wedged-health", server_impl="python") as (
                server,
                ctl,
                _ch,
            ):
                # Wedged _check_health timed out -> transitioned to NOT_SERVING instead of hanging.
                assert server._last_engine_ok is False
                assert server.health_servicer.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING
                assert calls == 1

                # Control.Health(probe=False) reuses the bounded single-flight check instead of
                # spawning a second worker thread or hanging indefinitely.
                health_resp = await asyncio.wait_for(
                    ctl.Health(pb.control_pb2.HealthRequest(probe=False)),
                    timeout=2.0,
                )
                assert health_resp.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING
                assert calls == 1

                # Second _check_engine_health while first worker thread is still wedged returns False
                # immediately without spawning a duplicate thread (single-flight).
                assert await server._check_engine_health() is False
                assert calls == 1

                # Unblock the worker thread, allow it to finish, then a subsequent probe succeeds.
                release_evt.set()
                if server._engine_health_task is not None:
                    await asyncio.wait_for(asyncio.shield(server._engine_health_task), timeout=2.0)
                assert await server._check_engine_health() is True
                assert server._last_engine_ok is True
                assert calls == 2
        finally:
            release_evt.set()

    run_async(_run())


def test_lazy_iteration_stats_conversion_and_http2_server_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify lazy IterationStats protobuf conversion and HTTP/2 flow-control server options."""
    from tensorrt_llm.executor.grpc import control_servicer as cs
    from tensorrt_llm.executor.grpc.server import _SERVER_OPTIONS

    # Verify HTTP/2 flow-control options align with native C++ EngineGrpcServer.
    opts = dict(_SERVER_OPTIONS)
    assert opts["grpc.http2.bdp_probe"] == 1
    assert opts["grpc.http2.lookahead_bytes"] == 4 * 1024 * 1024

    async def _run() -> None:
        llm = FakeLLM()
        async with _control_client(llm, "m-lazy-stats") as (server, ctl, ch):
            orig_convert = cs._convert_iteration_stat
            convert_calls = 0

            def _counting_convert(raw: object) -> object:
                nonlocal convert_calls
                convert_calls += 1
                return orig_convert(raw)

            monkeypatch.setattr(cs, "_convert_iteration_stat", _counting_convert)

            # 1) Without an active iter_stats subscriber, record_iteration_stat stores raw objects
            #    and performs ZERO protobuf conversions.
            assert server.session_servicer.has_iter_stats_subscriber() is False
            ret1 = server.control_servicer.record_iteration_stat(
                {"iter": 1, "numActiveRequests": 2}
            )
            ret2 = server.control_servicer.record_iteration_stat(
                {"iter": 2, "numActiveRequests": 3}
            )
            assert ret1 is None
            assert ret2 is None
            assert convert_calls == 0

            # 2) Calling GetIterationStats converts the buffered entries on demand and caches them.
            sess_stub = grpc_stubs.SessionServiceStub(ch)

            resp1 = await ctl.GetIterationStats(pb.control_pb2.GetIterationStatsRequest())
            assert [s.iter for s in resp1.stats] == [1, 2]
            assert resp1.stats[0].num_active_requests == 2
            assert convert_calls == 2

            # Second GetIterationStats call reuses cached protobufs (no redundant conversion).
            resp2 = await ctl.GetIterationStats(
                pb.control_pb2.GetIterationStatsRequest(since_iter=1)
            )
            assert [s.iter for s in resp2.stats] == [2]
            assert convert_calls == 2

            # 3) With an active iter_stats subscriber, record_iteration_stat converts eagerly
            #    and pushes the protobuf onto the subscribed session stream.
            call = await _open_iter_stats_session(sess_stub, "stats-sub")
            assert server.session_servicer.has_iter_stats_subscriber() is True

            pb_stat = server.control_servicer.record_iteration_stat(
                {"iter": 3, "numActiveRequests": 5}
            )
            assert pb_stat is not None
            assert pb_stat.iter == 3
            assert convert_calls == 3

            pushed = await asyncio.wait_for(call.read(), timeout=3.0)
            assert pushed.WhichOneof("payload") == "iteration_stats"
            assert pushed.iteration_stats.iter == 3
            assert pushed.iteration_stats.num_active_requests == 5

            await call.done_writing()
            assert await asyncio.wait_for(call.read(), timeout=2.0) == grpc.aio.EOF

    run_async(_run())


def test_poll_backend_kv_events_serialization_and_nested_batch_flattening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent _poll_backend_kv_events calls serialize and flatten nested/empty batches."""

    async def _run() -> None:
        llm = FakeLLM(kv_events_enabled=True)
        active_polls = 0
        max_concurrent_polls = 0
        batches: list[list[object]] = [
            [
                None,
                {},
                "{}",
                [
                    {
                        "event_id": 1,
                        "data": {"type": "created", "num_blocks_per_cache_level": [64]},
                    },
                    {"event_id": 2, "data": {"type": "removed", "block_hashes": [10]}},
                ],
                json.dumps(
                    [
                        {},
                        {"event_id": 3, "data": {"type": "removed", "block_hashes": [11]}},
                    ]
                ),
            ],
            [
                {"event_id": 4, "data": {"type": "removed", "block_hashes": [12]}},
            ],
        ]

        async def _slow_get_kv_events(_timeout: float = 0) -> list[object]:
            nonlocal active_polls, max_concurrent_polls
            active_polls += 1
            max_concurrent_polls = max(max_concurrent_polls, active_polls)
            try:
                await asyncio.sleep(0.05)
                return batches.pop(0) if batches else []
            finally:
                active_polls -= 1

        monkeypatch.setattr(llm, "get_kv_cache_events", _slow_get_kv_events)
        async with _control_client(llm, "m-kv-poll-lock") as (server, ctl, _ch):
            c1, c2 = await asyncio.gather(
                server.control_servicer._poll_backend_kv_events(),
                server.control_servicer._poll_backend_kv_events(),
            )
            assert max_concurrent_polls == 1
            # Single-flight: both concurrent callers share the in-flight poll of the first batch.
            assert [c1, c2] == [3, 3]
            # Next sequential poll drains the second batch.
            c3 = await server.control_servicer._poll_backend_kv_events()
            assert c3 == 1

            pulled = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert [e.event_id for e in pulled.events] == [1, 2, 3, 4]
            assert pulled.truncated is False

    run_async(_run())


def test_admin_sleep_wakeup_and_memory_status_unimplemented_when_sleep_config_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AdminCapabilities and Admin RPC reject sleep, wakeup, and get_memory_status when sleep_config=None."""

    async def _run() -> None:
        llm = FakeLLM(enable_admin=True)
        llm.args.sleep_config = None
        # Attach both llm-level and executor-level sleep/wakeup methods to ensure every path
        # respects the sleep_config gate.
        monkeypatch.setattr(llm, "sleep", lambda _tags=None: None, raising=False)
        monkeypatch.setattr(llm, "wakeup", lambda _tags=None: None, raising=False)
        monkeypatch.setattr(llm._executor, "sleep", lambda _tags: None, raising=False)
        monkeypatch.setattr(llm._executor, "wakeup", lambda _tags: None, raising=False)

        async with _control_client(
            llm,
            "m-nosleep-cfg",
            admin_capabilities={"sleep_wakeup": True, "memory_status": True},
            admin_api_key=_TEST_ADMIN_API_KEY,
        ) as (server, ctl, _ch):
            assert server.capabilities.admin.sleep_wakeup is False
            assert server.capabilities.admin.memory_status is False

            # First verify AdminCapabilities reject all three commands via ControlService.Admin.
            cmds = [
                pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand()),
                pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand()),
                pb.control_pb2.AdminRequest(
                    get_memory_status=pb.control_pb2.GetMemoryStatusCommand()
                ),
            ]
            for req in cmds:
                await _assert_rpc_error(
                    ctl.Admin(req, metadata=_TEST_ADMIN_METADATA),
                    grpc.StatusCode.UNIMPLEMENTED,
                )

            # Also verify ControlServiceServicer.Admin defense-in-depth sleep_config checks
            # directly by forcing admin capability flags True on the server capabilities.
            server.capabilities.admin.sleep_wakeup = True
            server.capabilities.admin.memory_status = True
            for req in cmds:
                await _assert_rpc_error(
                    ctl.Admin(req, metadata=_TEST_ADMIN_METADATA),
                    grpc.StatusCode.UNIMPLEMENTED,
                )

    run_async(_run())


def test_draining_not_flipped_to_serving_and_stop_unstarted_python_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Draining stays NOT_SERVING across health checks, and stop() on unstarted server is safe."""

    async def _run() -> None:
        # 1) Unstarted python EngineGrpcServer.stop() must not call grpc.aio.Server.stop().
        llm_unstarted = FakeLLM()
        s_unstarted = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm_unstarted,
            "m-unstarted-stop",
            health_check_interval_s=0,
            server_impl="python",
        )
        assert s_unstarted._server is not None
        assert s_unstarted._server_started is False

        stop_calls = 0
        orig_server_stop = s_unstarted._server.stop

        async def _spy_server_stop(grace: float | None = None) -> None:
            nonlocal stop_calls
            stop_calls += 1
            await orig_server_stop(grace=grace)

        monkeypatch.setattr(s_unstarted._server, "stop", _spy_server_stop)
        await s_unstarted.stop()
        assert stop_calls == 0

        # 2) Draining triggered mid-probe in start() and _monitor_health() never flips to SERVING.
        entered_probe = threading.Event()
        release_probe = threading.Event()
        probe_count = 0

        def _gated_health() -> bool:
            nonlocal probe_count
            probe_count += 1
            entered_probe.set()
            release_probe.wait(timeout=5.0)
            return True

        llm_start = FakeLLM()
        monkeypatch.setattr(llm_start, "_check_health", _gated_health)
        s_start = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm_start,
            "m-drain-start",
            health_check_interval_s=0,
            server_impl="python",
        )
        start_task = asyncio.create_task(s_start.start())
        try:
            await asyncio.to_thread(entered_probe.wait, 2.0)
            assert entered_probe.is_set()
            s_start.session_servicer.begin_draining("draining during startup")
            release_probe.set()
            await asyncio.wait_for(start_task, timeout=2.0)
            assert s_start.health_servicer.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING
        finally:
            release_probe.set()
            if not start_task.done():
                await asyncio.gather(start_task, return_exceptions=True)
            await s_start.stop()

        # 3) _monitor_health() while draining keeps probing executor health without flipping
        #    HealthState back to SERVING.
        mon_entered = threading.Event()
        mon_release = threading.Event()
        mon_probes = 0

        def _mon_health() -> bool:
            nonlocal mon_probes
            mon_probes += 1
            if mon_probes >= 2:
                mon_entered.set()
                mon_release.wait(timeout=5.0)
            return True

        llm_mon = FakeLLM()
        monkeypatch.setattr(llm_mon, "_check_health", _mon_health)
        try:
            async with running_server(
                llm_mon,
                "m-drain-monitor",
                health_check_interval_s=0.02,
                server_impl="python",
            ) as s_mon:
                assert s_mon.health_servicer.state == pb.control_pb2.HEALTH_STATE_SERVING
                await asyncio.to_thread(mon_entered.wait, 2.0)
                assert mon_entered.is_set()
                s_mon.session_servicer.begin_draining("draining during monitor probe")
                await s_mon.health_servicer.set_state(pb.control_pb2.HEALTH_STATE_NOT_SERVING)
                mon_release.set()
                await asyncio.sleep(0.08)
                assert mon_probes >= 2
                assert s_mon.health_servicer.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING
        finally:
            mon_release.set()

    run_async(_run())


def test_stop_before_or_during_start_does_not_leak_python_or_native_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling stop() before start() or concurrently with start() leaves neither transport running."""

    async def _run() -> None:
        # 1) Calling stop() before start() makes start() a no-op for both python and native paths.
        s_py_pre = EngineGrpcServer(
            "127.0.0.1",
            0,
            FakeLLM(),
            "m-stop-pre-py",
            health_check_interval_s=0,
            server_impl="python",
        )
        assert s_py_pre._server is not None
        py_pre_start_calls = 0
        orig_py_pre_start = s_py_pre._server.start

        async def _spy_py_pre_start() -> None:
            nonlocal py_pre_start_calls
            py_pre_start_calls += 1
            await orig_py_pre_start()

        monkeypatch.setattr(s_py_pre._server, "start", _spy_py_pre_start)
        await s_py_pre.stop()
        await s_py_pre.start()
        assert py_pre_start_calls == 0
        assert s_py_pre._server_started is False

        # 2) Concurrent stop() while python self._server.start() is suspended tears down _server.
        s_py_race = EngineGrpcServer(
            "127.0.0.1",
            0,
            FakeLLM(),
            "m-stop-race-py",
            health_check_interval_s=0,
            server_impl="python",
        )
        assert s_py_race._server is not None
        py_start_entered = asyncio.Event()
        py_start_release = asyncio.Event()
        py_stop_graces: list[float | None] = []
        orig_py_start = s_py_race._server.start
        orig_py_stop = s_py_race._server.stop

        async def _gated_py_start() -> None:
            py_start_entered.set()
            await py_start_release.wait()
            await orig_py_start()

        async def _spy_py_stop(grace: float | None = None) -> None:
            py_stop_graces.append(grace)
            await orig_py_stop(grace=grace)

        monkeypatch.setattr(s_py_race._server, "start", _gated_py_start)
        monkeypatch.setattr(s_py_race._server, "stop", _spy_py_stop)

        start_task = asyncio.create_task(s_py_race.start())
        try:
            await asyncio.wait_for(py_start_entered.wait(), timeout=2.0)
            # Launch stop() while _server.start() is still suspended: stop() must wait for
            # startup unwinding and then stop _server once with the caller's grace.
            stop_task = asyncio.create_task(s_py_race.stop(grace=1.25))
            await asyncio.sleep(0.02)
            assert py_stop_graces == []
            py_start_release.set()
            await asyncio.wait_for(asyncio.gather(start_task, stop_task), timeout=2.0)
            assert py_stop_graces == [pytest.approx(1.25, abs=0.2)]
            assert s_py_race._server_started is False
            assert s_py_race._health_task is None
        finally:
            py_start_release.set()
            if not start_task.done():
                await asyncio.gather(start_task, return_exceptions=True)

        # 3) Concurrent stop() while _native_transport.start() is suspended tears down _native_transport once.
        class _FakeNativeTransport:
            def __init__(self) -> None:
                self.start_entered = asyncio.Event()
                self.start_release = asyncio.Event()
                self.started = False
                self.running = False
                self.stop_graces: list[float] = []

            async def start(self) -> None:
                self.start_entered.set()
                await self.start_release.wait()
                self.started = True
                self.running = True

            async def stop(self, grace: float = 5.0) -> None:
                self.stop_graces.append(grace)
                self.running = False

            def set_health_state(self, *_args: object, **_kwargs: object) -> None:
                return None

            def sync_disagg_counters_to_load_snapshot(self) -> None:
                return None

        s_nat_race = EngineGrpcServer(
            "127.0.0.1",
            0,
            FakeLLM(),
            "m-stop-race-native",
            health_check_interval_s=0,
            server_impl="python",
        )
        fake_native = _FakeNativeTransport()
        s_nat_race._server = None
        monkeypatch.setattr(s_nat_race, "_native_transport", fake_native)

        nat_start_task = asyncio.create_task(s_nat_race.start())
        try:
            await asyncio.wait_for(fake_native.start_entered.wait(), timeout=2.0)
            nat_stop_task = asyncio.create_task(s_nat_race.stop(grace=1.5))
            await asyncio.sleep(0.02)
            assert fake_native.stop_graces == []
            # Letting native start() finish lets _run_stop() tear down the transport once with grace=1.5.
            fake_native.start_release.set()
            await asyncio.wait_for(asyncio.gather(nat_start_task, nat_stop_task), timeout=2.0)
            assert fake_native.started is True
            assert fake_native.running is False
            assert fake_native.stop_graces == [pytest.approx(1.5, abs=0.2)]
            assert s_nat_race._health_task is None
        finally:
            fake_native.start_release.set()
            if not nat_start_task.done():
                await asyncio.gather(nat_start_task, return_exceptions=True)

        # 4) Calling stop() before start() with _native_transport also leaves native transport unstarted.
        s_nat_pre = EngineGrpcServer(
            "127.0.0.1",
            0,
            FakeLLM(),
            "m-stop-pre-native",
            health_check_interval_s=0,
            server_impl="python",
        )
        fake_native_pre = _FakeNativeTransport()
        fake_native_pre.start_release.set()
        s_nat_pre._server = None
        monkeypatch.setattr(s_nat_pre, "_native_transport", fake_native_pre)
        await s_nat_pre.stop()
        await s_nat_pre.start()
        assert fake_native_pre.started is False
        assert fake_native_pre.running is False

    run_async(_run())


def test_kv_events_attention_dp_multi_rank_overlapping_ids_not_dropped() -> None:
    """Multi-rank attention-DP events with overlapping per-rank IDs reach all subscribers without drops."""

    async def _run() -> None:
        llm = FakeLLM(kv_events_enabled=True, enable_attention_dp=True, tp=2)
        async with _control_client(llm, "m-kv-adp") as (server, ctl, _ch):
            # Open a live push subscriber before any events arrive.
            live_stream = ctl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(),
                timeout=5.0,
            )
            # Let the server register the live subscription cursor before publishing.
            first_read = asyncio.create_task(live_stream.read())
            await asyncio.sleep(0.05)

            # Rank 0 produces events 0..5.
            rank0_events = [
                {
                    "event_id": i,
                    "attention_dp_rank": 0,
                    "data": {"type": "removed", "block_hashes": [100 + i]},
                }
                for i in range(6)
            ]
            await server.control_servicer.publish_kv_events(rank0_events)

            batch1 = await asyncio.wait_for(first_read, timeout=2.0)
            assert batch1.truncated is False
            assert len(batch1.events) == 6
            assert [(e.dp_rank, list(e.removed.block_hashes)) for e in batch1.events] == [
                (0, [100 + i]) for i in range(6)
            ]

            # Rank 1 produces overlapping per-rank events 0..2.
            rank1_events = [
                {
                    "event_id": i,
                    "attention_dp_rank": 1,
                    "data": {"type": "removed", "block_hashes": [200 + i]},
                }
                for i in range(3)
            ]
            await server.control_servicer.publish_kv_events(rank1_events)

            batch2 = await asyncio.wait_for(live_stream.read(), timeout=2.0)
            assert batch2.truncated is False
            assert len(batch2.events) == 3
            assert [(e.dp_rank, list(e.removed.block_hashes)) for e in batch2.events] == [
                (1, [200 + i]) for i in range(3)
            ]
            # Wire event_ids across both batches must be strictly increasing.
            all_live_ids = [int(e.event_id) for e in batch1.events] + [
                int(e.event_id) for e in batch2.events
            ]
            assert all_live_ids == sorted(all_live_ids)
            assert len(set(all_live_ids)) == 9
            live_stream.cancel()

            # GetKvEvents (unary pull) must deliver all 9 events across both ranks exactly once.
            pulled_first = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=5))
            assert pulled_first.truncated is False
            pulled_rest = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert pulled_rest.truncated is False
            pulled_all = list(pulled_first.events) + list(pulled_rest.events)
            assert len(pulled_all) == 9
            assert [(e.dp_rank, list(e.removed.block_hashes)) for e in pulled_all] == [
                (0, [100 + i]) for i in range(6)
            ] + [(1, [200 + i]) for i in range(3)]
            pulled_empty = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert len(pulled_empty.events) == 0
            assert pulled_empty.truncated is False

            # Reconnecting SubscribeKvEvents from the last rank-0 wire event_id receives all 3 rank-1 events.
            resume_cursor = int(batch1.events[-1].event_id)
            resumed = ctl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(from_event_id=resume_cursor),
                timeout=5.0,
            )
            resumed_batch = await asyncio.wait_for(resumed.read(), timeout=2.0)
            assert resumed_batch.truncated is False
            assert [(e.dp_rank, list(e.removed.block_hashes)) for e in resumed_batch.events] == [
                (1, [200 + i]) for i in range(3)
            ]
            resumed.cancel()

    run_async(_run())


def test_cancelled_kv_events_poll_does_not_drop_drained_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling SubscribeKvEvents mid-drain still publishes the drained batch into the ring."""

    async def _run() -> None:
        llm = FakeLLM(kv_events_enabled=True)
        drain_entered = threading.Event()
        drain_release = threading.Event()
        queued: list[dict[str, object]] = [
            {"event_id": 10, "data": {"type": "removed", "block_hashes": [1010]}},
            {"event_id": 11, "data": {"type": "removed", "block_hashes": [1011]}},
        ]

        def _blocking_get_kv_events(_timeout: float = 0) -> list[dict[str, object]]:
            # Destructively pop items before blocking, matching LLM.get_kv_cache_events(0).
            popped = list(queued)
            queued.clear()
            if popped:
                drain_entered.set()
                drain_release.wait(timeout=5.0)
            return popped

        monkeypatch.setattr(llm, "get_kv_cache_events", _blocking_get_kv_events)
        try:
            async with _control_client(llm, "m-kv-cancel-drain") as (_server, ctl, _ch):
                # Start SubscribeKvEvents, which triggers the initial destructive drain.
                sub = ctl.SubscribeKvEvents(
                    pb.control_pb2.SubscribeKvEventsRequest(from_event_id=0),
                    timeout=5.0,
                )
                read_task = asyncio.create_task(sub.read())
                await asyncio.to_thread(drain_entered.wait, 2.0)
                assert drain_entered.is_set()
                # Backend queue is now empty because the destructive drain popped the events.
                assert queued == []

                # Cancel the subscribing RPC while the backend drain thread is still running.
                sub.cancel()
                with contextlib.suppress(asyncio.CancelledError, grpc.aio.AioRpcError):
                    await asyncio.wait_for(read_task, timeout=2.0)

                # Release the worker thread: the shielded servicer task must still publish the batch.
                drain_release.set()

                # A subsequent GetKvEvents pull (and a new SubscribeKvEvents) must observe both events.
                pulled = await asyncio.wait_for(
                    ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10)),
                    timeout=2.0,
                )
                assert [int(e.event_id) for e in pulled.events] == [10, 11]
                assert [list(e.removed.block_hashes) for e in pulled.events] == [[1010], [1011]]
        finally:
            drain_release.set()

    run_async(_run())


def test_subscribed_session_receives_iteration_stats_without_get_iteration_stats_rpc() -> None:
    """A session with want_iteration_stats=True receives backend samples without calling GetIterationStats."""

    async def _run() -> None:
        llm = FakeLLM()
        async with _control_client(llm, "m-iter-bg-push") as (_server, _ctl, ch):
            sess_stub = grpc_stubs.SessionServiceStub(ch)
            stream = await _open_iter_stats_session(sess_stub, "iter-push-only")
            try:
                llm._iter_stats_queue.extend(
                    [
                        {"iter": 21, "iterLatencyMS": 1.5, "numActiveRequests": 1},
                        {"iter": 22, "iterLatencyMS": 2.0, "numActiveRequests": 2},
                    ]
                )
                pushed_iters: list[int] = []
                while len(pushed_iters) < 2:
                    msg = await asyncio.wait_for(stream.read(), timeout=3.0)
                    if msg.WhichOneof("payload") == "iteration_stats":
                        pushed_iters.append(int(msg.iteration_stats.iter))
                assert pushed_iters == [21, 22]
            finally:
                stream.cancel()

    run_async(_run())


def test_kv_events_non_contiguous_initial_id_not_truncated_without_eviction() -> None:
    """Non-contiguous or >1 initial backend event_id must not report truncated=True when no eviction occurred."""

    async def _run() -> None:
        llm = FakeLLM(kv_events_enabled=True)
        async with _control_client(llm, "m-kv-noncontig") as (server, ctl, _ch):
            # Publish initial events starting at event_id=100 (and a non-contiguous gap to 105)
            # with zero ring evictions.
            await server.control_servicer.publish_kv_events(
                [
                    {"event_id": 100, "data": {"type": "removed", "block_hashes": [100]}},
                    {"event_id": 105, "data": {"type": "removed", "block_hashes": [105]}},
                ]
            )

            # Subscribe from_event_id=10 (and 0) must deliver both events with truncated=False.
            for start_cursor in (10, 0):
                sub = ctl.SubscribeKvEvents(
                    pb.control_pb2.SubscribeKvEventsRequest(from_event_id=start_cursor),
                    timeout=5.0,
                )
                batch = await asyncio.wait_for(sub.read(), timeout=2.0)
                assert [int(e.event_id) for e in batch.events] == [100, 105]
                assert batch.truncated is False
                sub.cancel()

            # GetKvEvents pull must also report truncated=False.
            pulled = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert [int(e.event_id) for e in pulled.events] == [100, 105]
            assert pulled.truncated is False

            # Shrink ring capacity to 2 and publish one more event to cause an actual eviction
            # of event_id=100; resuming from from_event_id=10 must now report truncated=True.
            async with server.control_servicer._kv_events_cond:
                existing = list(server.control_servicer._kv_events_ring)
                server.control_servicer._kv_events_ring = type(
                    server.control_servicer._kv_events_ring
                )(existing, maxlen=2)
            await server.control_servicer.publish_kv_events(
                [{"event_id": 110, "data": {"type": "removed", "block_hashes": [110]}}]
            )
            sub_evicted = ctl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(from_event_id=99),
                timeout=5.0,
            )
            evicted_batch = await asyncio.wait_for(sub_evicted.read(), timeout=2.0)
            assert [int(e.event_id) for e in evicted_batch.events] == [105, 110]
            assert evicted_batch.truncated is True
            sub_evicted.cancel()

            # Resuming at from_event_id=100 (equal to the last evicted event_id) lost no events
            # despite the non-contiguous gap to 105 -> truncated must be False.
            sub_exact = ctl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(from_event_id=100),
                timeout=5.0,
            )
            exact_batch = await asyncio.wait_for(sub_exact.read(), timeout=2.0)
            assert [int(e.event_id) for e in exact_batch.events] == [105, 110]
            assert exact_batch.truncated is False
            sub_exact.cancel()

            # Subscribing with from_event_id ahead of the ring's current high-water mark keeps
            # the event_id floor across future publishes so only IDs > from_event_id are delivered.
            # Evicting events <= from_event_id must NOT trigger truncated=True, whereas evicting
            # an unseen event > from_event_id MUST trigger truncated=True.
            sub_future = ctl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(from_event_id=150),
                timeout=5.0,
            )
            await asyncio.sleep(0.05)
            # Ring has maxlen=2; publishing 120, 130, 151 evicts 105, 110, 120 (all <= 150).
            await server.control_servicer.publish_kv_events(
                [
                    {"event_id": 120, "data": {"type": "removed", "block_hashes": [120]}},
                    {"event_id": 130, "data": {"type": "removed", "block_hashes": [130]}},
                    {"event_id": 151, "data": {"type": "removed", "block_hashes": [151]}},
                ]
            )
            future_batch = await asyncio.wait_for(sub_future.read(), timeout=2.0)
            assert [int(e.event_id) for e in future_batch.events] == [151]
            assert future_batch.truncated is False

            # Now publish 3 more events above 151 so event 152 (> 150) is evicted before read.
            await server.control_servicer.publish_kv_events(
                [
                    {"event_id": 152, "data": {"type": "removed", "block_hashes": [152]}},
                    {"event_id": 153, "data": {"type": "removed", "block_hashes": [153]}},
                    {"event_id": 154, "data": {"type": "removed", "block_hashes": [154]}},
                ]
            )
            evicted_above_floor = await asyncio.wait_for(sub_future.read(), timeout=2.0)
            assert [int(e.event_id) for e in evicted_above_floor.events] == [153, 154]
            assert evicted_above_floor.truncated is True
            sub_future.cancel()

    run_async(_run())


def test_get_kv_events_pull_reports_eviction_truncation_only_once() -> None:
    """Repeated GetKvEvents calls after a ring eviction must not repeatedly report truncated=True."""

    async def _run() -> None:
        llm = FakeLLM(kv_events_enabled=True)
        async with _control_client(llm, "m-kv-pull-evict") as (server, ctl, _ch):
            # Configure a small ring (maxlen=2) so publishing 3 events evicts the first one.
            async with server.control_servicer._kv_events_cond:
                server.control_servicer._kv_events_ring = type(
                    server.control_servicer._kv_events_ring
                )(maxlen=2)

            await server.control_servicer.publish_kv_events(
                [
                    {"event_id": 1, "data": {"type": "removed", "block_hashes": [1]}},
                    {"event_id": 2, "data": {"type": "removed", "block_hashes": [2]}},
                    {"event_id": 3, "data": {"type": "removed", "block_hashes": [3]}},
                ]
            )

            # First pull observes the eviction truncation once alongside remaining events.
            b1 = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert [int(e.event_id) for e in b1.events] == [2, 3]
            assert b1.truncated is True

            # Subsequent pulls on an unchanged ring must report truncated=False.
            b2 = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert len(b2.events) == 0
            assert b2.truncated is False

            # Even if the ring is cleared after an eviction (no new evictions), repeated pulls stay False.
            async with server.control_servicer._kv_events_cond:
                server.control_servicer._kv_events_ring.clear()
            b3 = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert len(b3.events) == 0
            assert b3.truncated is False

            # Also verify initial empty-ring post-eviction pull only reports truncated=True once.
            async with server.control_servicer._kv_events_cond:
                server.control_servicer._kv_events_pull_cursor_seq = None
                server.control_servicer._kv_events_pull_evicted_seq_seen = 0
            b4 = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert len(b4.events) == 0
            assert b4.truncated is True

            b5 = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert len(b5.events) == 0
            assert b5.truncated is False

    run_async(_run())


def test_admin_get_memory_report_blob_quota_exceeded_returns_resource_exhausted() -> None:
    """Admin get_memory_report overflow exceeding BlobStore quota aborts with RESOURCE_EXHAUSTED."""

    async def _run() -> None:
        large_report = {
            "rank": 0,
            "allocated_bytes": 65536,
            "detail": "z" * 4096,
        }
        llm = FakeLLM(enable_admin=True, memory_reports=[large_report])
        async with _control_client(
            llm,
            "m-admin-blob-quota",
            admin_capabilities={"memory_report": True},
            admin_api_key=_TEST_ADMIN_API_KEY,
            session_blob_quota_bytes=2048,
            host_blob_quota_bytes=2048,
        ) as (server, ctl, _ch):
            # Force inline threshold below the serialized report payload size so it spills to BlobStore,
            # while the combined payload exceeds the 2048-byte blob quota.
            server._control._max_inline_memory_report_bytes = 1024
            await _assert_rpc_error(
                ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        get_memory_report=pb.control_pb2.GetMemoryReportCommand()
                    ),
                    metadata=_TEST_ADMIN_METADATA,
                ),
                grpc.StatusCode.RESOURCE_EXHAUSTED,
            )

    run_async(_run())


def test_admin_authentication_tcp_fail_closed_api_key_and_unix_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Admin RPC fails closed on unauthenticated TCP, enforces private 0700 unix: dir, and accepts API keys."""

    async def _run() -> None:
        # 1) Non-unix TCP binding without admin_api_key rejects Admin with PERMISSION_DENIED.
        monkeypatch.delenv("TLLM_ENGINE_GRPC_ADMIN_API_KEY", raising=False)
        llm_no_key = FakeLLM(enable_admin=True)
        async with _control_client(
            llm_no_key,
            "m-admin-no-key",
            admin_capabilities={"reset_prefix_cache": True},
        ) as (_srv, ctl, _ch):
            await _assert_rpc_error(
                ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
                    )
                ),
                grpc.StatusCode.PERMISSION_DENIED,
            )

        # 2) Configured admin_api_key accepts x-trtllm-admin-api-key and Bearer headers, rejects missing/wrong.
        llm_keyed = FakeLLM(enable_admin=True)
        async with _control_client(
            llm_keyed,
            "m-admin-keyed",
            admin_capabilities={"reset_prefix_cache": True},
            admin_api_key="super-secret-token",
        ) as (_srv, ctl, _ch):
            req = pb.control_pb2.AdminRequest(
                reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
            )
            await _assert_rpc_error(ctl.Admin(req), grpc.StatusCode.PERMISSION_DENIED)
            await _assert_rpc_error(
                ctl.Admin(req, metadata=((_ADMIN_API_KEY_HEADER, "wrong-token"),)),
                grpc.StatusCode.PERMISSION_DENIED,
            )
            await _assert_rpc_error(
                ctl.Admin(req, metadata=(("authorization", "Bearer wrong-token"),)),
                grpc.StatusCode.PERMISSION_DENIED,
            )
            r1 = await ctl.Admin(req, metadata=((_ADMIN_API_KEY_HEADER, "super-secret-token"),))
            assert r1.message == "ok"
            r2 = await ctl.Admin(req, metadata=(("authorization", "Bearer super-secret-token"),))
            assert r2.message == "ok"

        # 3) unix-abstract: without admin_api_key fails construction when admin is enabled.
        with pytest.raises(ValueError, match="admin_api_key"):
            EngineGrpcServer(
                "unix-abstract:trtllm_admin_test_unauth",
                0,
                FakeLLM(enable_admin=True),
                "m-admin-abstract",
                admin_capabilities={"reset_prefix_cache": True},
                health_check_interval_s=0,
                server_impl="python",
            )

        # 4) unix: socket inside a non-private (0755) directory without admin_api_key fails construction.
        public_dir = tmp_path / "public_sock_dir"
        public_dir.mkdir(mode=0o755)
        public_dir.chmod(0o755)
        with pytest.raises(ValueError, match="0700"):
            EngineGrpcServer(
                f"unix://{public_dir / 'admin.sock'}",
                0,
                FakeLLM(enable_admin=True),
                "m-admin-unix-public",
                admin_capabilities={"reset_prefix_cache": True},
                health_check_interval_s=0,
                server_impl="python",
            )

        # 5) unix: socket inside a symlinked parent directory without admin_api_key fails construction.
        private_target = tmp_path / "private_target"
        private_target.mkdir(mode=0o700)
        private_target.chmod(0o700)
        symlink_dir = tmp_path / "symlink_sock_dir"
        symlink_dir.symlink_to(private_target)
        with pytest.raises(ValueError, match="symlink"):
            EngineGrpcServer(
                f"unix://{symlink_dir / 'admin.sock'}",
                0,
                FakeLLM(enable_admin=True),
                "m-admin-unix-symlink",
                admin_capabilities={"reset_prefix_cache": True},
                health_check_interval_s=0,
                server_impl="python",
            )

        # 6) unix: socket inside a private (0700) directory allows unauthenticated Admin.
        private_dir = tmp_path / "private_sock_dir"
        private_dir.mkdir(mode=0o700)
        private_dir.chmod(0o700)
        sock_path = private_dir / "admin.sock"
        unix_addr = f"unix://{sock_path}"
        llm_unix = FakeLLM(enable_admin=True)
        srv_unix = EngineGrpcServer(
            unix_addr,
            0,
            llm_unix,
            "m-admin-unix",
            admin_capabilities={"reset_prefix_cache": True},
            health_check_interval_s=0,
            server_impl="python",
        )
        await srv_unix.start()
        try:
            async with grpc.aio.insecure_channel(unix_addr) as ch_unix:
                ctl_unix = grpc_stubs.ControlServiceStub(ch_unix)
                r_unix = await ctl_unix.Admin(
                    pb.control_pb2.AdminRequest(
                        reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
                    )
                )
                assert r_unix.message == "ok"
        finally:
            await srv_unix.stop()

        # 7) Non-private unix: socket with explicit admin_api_key is permitted and enforces the key.
        keyed_unix_addr = f"unix://{public_dir / 'admin_keyed.sock'}"
        srv_unix_keyed = EngineGrpcServer(
            keyed_unix_addr,
            0,
            FakeLLM(enable_admin=True),
            "m-admin-unix-keyed",
            admin_capabilities={"reset_prefix_cache": True},
            admin_api_key="unix-secret",
            health_check_interval_s=0,
            server_impl="python",
        )
        await srv_unix_keyed.start()
        try:
            async with grpc.aio.insecure_channel(keyed_unix_addr) as ch_unix_keyed:
                ctl_unix_keyed = grpc_stubs.ControlServiceStub(ch_unix_keyed)
                req = pb.control_pb2.AdminRequest(
                    reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
                )
                await _assert_rpc_error(
                    ctl_unix_keyed.Admin(req), grpc.StatusCode.PERMISSION_DENIED
                )
                r_ok = await ctl_unix_keyed.Admin(
                    req, metadata=((_ADMIN_API_KEY_HEADER, "unix-secret"),)
                )
                assert r_ok.message == "ok"
        finally:
            await srv_unix_keyed.stop()

    run_async(_run())


def test_convert_kv_event_v2_hex_hashes_mm_token_strings_and_bad_event_resilience() -> None:
    """_convert_kv_event handles V2 hex hashes/tokens + v2_sha256_64 relabeling; bad events set truncated=True."""
    parent_hex = "0102030405060708" + "aa" * 24
    block_hex = "1122334455667788" + "bb" * 24
    expected_parent = int.from_bytes(bytes.fromhex("0102030405060708"), "big", signed=False)
    expected_block = int.from_bytes(bytes.fromhex("1122334455667788"), "big", signed=False)
    mm_digest_hex = "cc" * 32

    stored_raw = {
        "event_id": 10,
        "hash_algo": "v2_sha256",
        "data": {
            "type": "stored",
            "parent_hash": parent_hex,
            "blocks": [
                {
                    "block_hash": block_hex,
                    "cache_level": 0,
                    "priority": 35,
                    "tokens": [42, mm_digest_hex, {"token_id": mm_digest_hex, "token_extra_id": 7}],
                    "mm_keys": [{"hash": mm_digest_hex, "start_offset": 1}],
                }
            ],
        },
    }
    ev_stored = _convert_kv_event(stored_raw, fallback_id=1)
    assert ev_stored.hash_algo == "v2_sha256_64"
    assert ev_stored.stored.parent_hash == expected_parent
    assert ev_stored.stored.blocks[0].block_hash == expected_block
    assert [t.token_id for t in ev_stored.stored.blocks[0].tokens] == [42, 0, 0]
    assert ev_stored.stored.blocks[0].tokens[2].token_extra_id == 7
    assert ev_stored.stored.blocks[0].mm_keys[0].hash == bytes.fromhex(mm_digest_hex)

    created_ev = _convert_kv_event(
        {
            "event_id": 11,
            "hash_algo": "v2_sha256",
            "data": {"type": "created", "num_blocks_per_cache_level": [128]},
        },
        fallback_id=2,
    )
    assert created_ev.hash_algo == "v2_sha256_64"
    assert created_ev.kind == pb.stats_pb2.KV_EVENT_KIND_CREATED

    removed_ev = _convert_kv_event(
        {
            "event_id": 12,
            "hash_algo": "v2_sha256",
            "data": {"type": "removed", "block_hashes": [block_hex]},
        },
        fallback_id=3,
    )
    assert removed_ev.hash_algo == "v2_sha256_64"
    assert list(removed_ev.removed.block_hashes) == [expected_block]

    updated_ev = _convert_kv_event(
        {
            "event_id": 13,
            "hash_algo": "v2_sha256",
            "data": {"type": "updated", "block_hash": block_hex},
        },
        fallback_id=4,
    )
    assert updated_ev.hash_algo == "v2_sha256_64"
    assert updated_ev.updated.block_hash == expected_block

    # Bad event inside publish_kv_events is skipped without aborting the batch and sets truncated=True.
    async def _run() -> None:
        llm = FakeLLM(kv_events_enabled=True)
        async with _control_client(llm, "m-kv-v2-bad") as (server, ctl, _ch):
            await server.control_servicer.publish_kv_events(
                [
                    {"event_id": 1, "data": {"type": "removed", "block_hashes": [block_hex]}},
                    {"event_id": 2, "data": {"type": "removed", "block_hashes": ["not-a-hash!"]}},
                    {"event_id": 3, "data": {"type": "removed", "block_hashes": [parent_hex]}},
                ]
            )
            pulled = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert pulled.truncated is True
            assert [int(e.event_id) for e in pulled.events] == [1, 3]
            assert [list(e.removed.block_hashes) for e in pulled.events] == [
                [expected_block],
                [expected_parent],
            ]

    run_async(_run())


def test_lora_registry_allows_more_than_max_loras_distinct_registrations() -> None:
    """LoraRegistry keeps registrations uncapped beyond max_loras while preserving path conflicts."""
    reg = LoraRegistry(max_loras=1)
    info1, added1 = reg.load(1, "a1", "/loras/a1")
    info2, added2 = reg.load(2, "a2", "/loras/a2")
    info3, added3 = reg.register_on_demand(3, "a3", "/loras/a3")
    assert added1 and added2 and added3
    assert [a.adapter_id for a in reg.list_adapters()] == [1, 2, 3]
    assert info1.path == "/loras/a1"
    assert info2.path == "/loras/a2"
    assert info3.path == "/loras/a3"

    with pytest.raises(ValueError):
        reg.load(1, "a1-conflict", "/loras/other")


def test_health_probe_end_id_forced_bos_and_non_token_input_models() -> None:
    """Health(probe=True) sets end_id=-1, uses max_tokens=2 for forced_bos models, and skips non-token models."""

    async def _run() -> None:
        # 1) skip_tokenizer_init / no tokenizer: probe must pass end_id=-1.
        llm_no_tok = FakeLLM()
        async with _control_client(llm_no_tok, "m-probe-notok") as (_s1, ctl, _ch):
            h = await ctl.Health(pb.control_pb2.HealthRequest(probe=True))
            assert h.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert len(llm_no_tok.submitted_calls) == 1
            sp = llm_no_tok.submitted_calls[0]["sampling_params"]
            assert getattr(sp, "end_id", None) == -1
            assert getattr(sp, "max_tokens", None) == 1

        # 2) BART-like model with forced_bos_token_id: probe passes max_tokens=2 and end_id=-1.
        llm_bart = FakeLLM()
        llm_bart._hf_model_config = types.SimpleNamespace(forced_bos_token_id=0)
        async with _control_client(llm_bart, "m-probe-bart") as (_s2, ctl, _ch):
            h = await ctl.Health(pb.control_pb2.HealthRequest(probe=True))
            assert h.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert len(llm_bart.submitted_calls) == 1
            sp = llm_bart.submitted_calls[0]["sampling_params"]
            assert getattr(sp, "end_id", None) == -1
            assert getattr(sp, "max_tokens", None) == 2

        # 2b) BART/mBART under transformers 5.5+: forced_bos_token_id lives only on
        #     _generation_config (not _hf_model_config).
        llm_bart_gen_cfg = FakeLLM()
        llm_bart_gen_cfg._hf_model_config = types.SimpleNamespace()
        llm_bart_gen_cfg._generation_config = types.SimpleNamespace(forced_bos_token_id=0)
        async with _control_client(llm_bart_gen_cfg, "m-probe-bart-gencfg") as (_s2b, ctl, _ch):
            h = await ctl.Health(pb.control_pb2.HealthRequest(probe=True))
            assert h.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert len(llm_bart_gen_cfg.submitted_calls) == 1
            sp = llm_bart_gen_cfg.submitted_calls[0]["sampling_params"]
            assert getattr(sp, "end_id", None) == -1
            assert getattr(sp, "max_tokens", None) == 2

        # 3) Whisper-like model with requires_encoder_features=True:
        #    probe skipped as ok without calling generate_async.
        llm_whisper = FakeLLM()
        llm_whisper.input_processor = types.SimpleNamespace(requires_encoder_features=True)
        async with _control_client(llm_whisper, "m-probe-whisper") as (_s_w, ctl, _ch):
            h = await ctl.Health(pb.control_pb2.HealthRequest(probe=True))
            assert h.state == pb.control_pb2.HEALTH_STATE_SERVING
            probe_items = [c for c in h.checks if c.name == "inference_probe"]
            assert len(probe_items) == 1
            assert probe_items[0].ok is True
            assert "skipped" in probe_items[0].message.lower()
            assert len(llm_whisper.submitted_calls) == 0

    run_async(_run())


def test_kv_events_byte_budgeted_chunking_in_subscribe_and_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SubscribeKvEvents and GetKvEvents split large KV event backlogs under the byte budget."""

    async def _run() -> None:
        llm = FakeLLM(kv_events_enabled=True)
        # Use a small byte budget so each ~1 KiB event must be delivered in its own batch.
        monkeypatch.setattr(
            "tensorrt_llm.executor.grpc.control_servicer._MAX_KV_EVENT_BATCH_BYTES",
            1500,
        )
        async with _control_client(llm, "m-kv-chunk") as (server, ctl, _ch):
            big_events = [
                {
                    "event_id": i,
                    "data": {
                        "type": "stored",
                        "blocks": [
                            {
                                "block_hash": 1000 + i,
                                "tokens": list(range(250)),
                                "cache_salt": "s" * 200,
                            }
                        ],
                    },
                }
                for i in (1, 2, 3)
            ]
            await server.control_servicer.publish_kv_events(big_events, truncated=True)

            # SubscribeKvEvents streams one event per batch, setting truncated=True only on the first.
            sub = ctl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(from_event_id=0),
                timeout=5.0,
            )
            batches = []
            for _ in range(3):
                batches.append(await asyncio.wait_for(sub.read(), timeout=2.0))
            sub.cancel()
            assert [[int(e.event_id) for e in b.events] for b in batches] == [[1], [2], [3]]
            assert [bool(b.truncated) for b in batches] == [True, False, False]

            # GetKvEvents also respects the byte budget and delivers the backlog across sequential calls.
            pulls = [
                await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
                for _ in range(3)
            ]
            assert [[int(e.event_id) for e in b.events] for b in pulls] == [[1], [2], [3]]
            assert [bool(b.truncated) for b in pulls] == [True, False, False]

            # A single event larger than the byte budget is still admitted (at least 1 event per batch).
            oversized = [
                {
                    "event_id": 4,
                    "data": {
                        "type": "stored",
                        "blocks": [
                            {
                                "block_hash": 2004,
                                "tokens": list(range(600)),
                                "cache_salt": "o" * 2000,
                            }
                        ],
                    },
                }
            ]
            await server.control_servicer.publish_kv_events(oversized)
            p_over = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert [int(e.event_id) for e in p_over.events] == [4]

    run_async(_run())


def test_kv_events_dead_engine_unavailable_and_bounded_hung_poll_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dead engine aborts KV RPCs with UNAVAILABLE; hung backend poll times out cleanly and marks truncated."""

    async def _run() -> None:
        # 1) Dead engine -> SubscribeKvEvents and GetKvEvents abort with UNAVAILABLE.
        llm_dead = FakeLLM(kv_events_enabled=True)
        async with _control_client(llm_dead, "m-kv-dead") as (server, ctl, _ch):
            # Active subscriber receives UNAVAILABLE when engine dies.
            sub_live = ctl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(),
                timeout=5.0,
            )
            read_task = asyncio.create_task(sub_live.read())
            await asyncio.sleep(0.05)
            server.mark_engine_dead("fatal")
            await _assert_rpc_error(read_task, grpc.StatusCode.UNAVAILABLE)

            # New SubscribeKvEvents and GetKvEvents immediately abort with UNAVAILABLE.
            sub_new = ctl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(from_event_id=0),
                timeout=5.0,
            )
            await _assert_rpc_error(sub_new.read(), grpc.StatusCode.UNAVAILABLE)
            await _assert_rpc_error(
                ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10)),
                grpc.StatusCode.UNAVAILABLE,
            )

        # 2) Hung backend poll times out without blocking later callers, and sets truncated=True once recovered.
        monkeypatch.setattr(
            "tensorrt_llm.executor.grpc.control_servicer._KV_POLL_TIMEOUT_SECONDS",
            0.1,
        )
        llm_hung = FakeLLM(kv_events_enabled=True)
        release_hung = threading.Event()
        call_idx = 0

        def _hung_then_ok(_timeout: float = 0) -> list[dict[str, object]]:
            nonlocal call_idx
            call_idx += 1
            if call_idx == 1:
                release_hung.wait(timeout=5.0)
                return []
            return [{"event_id": 50, "data": {"type": "removed", "block_hashes": [50]}}]

        monkeypatch.setattr(llm_hung, "get_kv_cache_events", _hung_then_ok)
        try:
            async with _control_client(llm_hung, "m-kv-hung") as (server, ctl, _ch):
                # First GetKvEvents hits the 0.1s poll timeout instead of hanging indefinitely.
                t0 = time.monotonic()
                b_timeout = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
                assert time.monotonic() - t0 < 1.5
                assert len(b_timeout.events) == 0

                # Second call while hung poll is past deadline returns immediately from the ring.
                t1 = time.monotonic()
                b_fast = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
                assert time.monotonic() - t1 < 0.5
                assert len(b_fast.events) == 0

                # Release the hung worker; the task finishes and publishes the pending truncation signal,
                # and the next poll delivers event 50.
                release_hung.set()
                await asyncio.sleep(0.05)
                b_recovered = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
                assert b_recovered.truncated is True
                assert [int(e.event_id) for e in b_recovered.events] == [50]
        finally:
            release_hung.set()

    run_async(_run())


def test_overlapping_healthy_checks_share_pending_probe_with_single_invocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlapping Health checks share the pending backend call and both report SERVING after 1 invocation."""

    async def _run() -> None:
        entered = threading.Event()
        release = threading.Event()
        calls = 0

        def _gated_healthy() -> bool:
            nonlocal calls
            calls += 1
            entered.set()
            release.wait(timeout=5.0)
            return True

        llm = FakeLLM()
        try:
            async with _control_client(llm, "m-health-overlap", server_impl="python") as (
                server,
                ctl,
                _ch,
            ):
                # Install gated check after startup probe has completed.
                monkeypatch.setattr(llm, "_check_health", _gated_healthy)

                async def _call_health() -> pb.control_pb2.HealthResponse:
                    return await ctl.Health(pb.control_pb2.HealthRequest())

                t1 = asyncio.create_task(_call_health())
                await asyncio.to_thread(entered.wait, 2.0)
                assert entered.is_set()

                # Start a second overlapping Health call before releasing the healthy worker.
                t2 = asyncio.create_task(_call_health())
                await asyncio.sleep(0.05)
                release.set()

                r1, r2 = await asyncio.gather(t1, t2)
                assert r1.state == pb.control_pb2.HEALTH_STATE_SERVING
                assert r2.state == pb.control_pb2.HEALTH_STATE_SERVING
                assert calls == 1

                # Verify ControlServiceServicer's standalone _check_engine_health_bounded path too.
                server.control_servicer._check_engine_health_fn = None
                entered.clear()
                release.clear()
                calls = 0

                s1 = asyncio.create_task(server.control_servicer._check_engine_health_bounded())
                await asyncio.to_thread(entered.wait, 2.0)
                s2 = asyncio.create_task(server.control_servicer._check_engine_health_bounded())
                await asyncio.sleep(0.05)
                release.set()

                ok1, ok2 = await asyncio.gather(s1, s2)
                assert ok1 is True and ok2 is True
                assert calls == 1
        finally:
            release.set()

    run_async(_run())


def test_server_options_merge_validation_and_session_limits_clamping() -> None:
    """_merge_server_options merges over defaults, validates sizes, extracts extra args, and clamps limits."""
    # 1) Merging preserves _SERVER_OPTIONS defaults (including 64 MiB max_receive_message_length).
    merged, max_recv, max_send, extra = _merge_server_options(
        [("grpc.keepalive_time_ms", 15_000), ("grpc.custom_str", "abc")]
    )
    merged_dict = dict(merged)
    assert merged_dict["grpc.max_receive_message_length"] == 64 * 1024 * 1024
    assert merged_dict["grpc.max_send_message_length"] == 64 * 1024 * 1024
    assert merged_dict["grpc.keepalive_time_ms"] == 15_000
    assert merged_dict["grpc.custom_str"] == "abc"
    assert max_recv == 64 * 1024 * 1024
    assert max_send == 64 * 1024 * 1024
    assert ("grpc.keepalive_time_ms", 15_000) in extra
    assert ("grpc.custom_str", "abc") in extra
    assert all(
        k not in ("grpc.max_receive_message_length", "grpc.max_send_message_length")
        for k, _ in extra
    )
    assert len(merged) == len(_SERVER_OPTIONS) + 1

    # 2) Separate send/receive limits and -1 handling (aligned across Python merged_options and native limits).
    merged_sep, r_sep, s_sep, extra_sep = _merge_server_options(
        [
            ("grpc.max_receive_message_length", 8 * 1024 * 1024),
            ("grpc.max_send_message_length", -1),
        ]
    )
    merged_sep_dict = dict(merged_sep)
    assert r_sep == 8 * 1024 * 1024
    assert s_sep == 64 * 1024 * 1024
    assert merged_sep_dict["grpc.max_receive_message_length"] == 8 * 1024 * 1024
    assert merged_sep_dict["grpc.max_send_message_length"] == 64 * 1024 * 1024
    assert extra_sep == []

    # 3) Invalid message sizes (0, < -1, > int32 max, bool, str) and invalid general option values/keys are rejected.
    for bad_val in (0, -2, -100, 2**31, True, "1024"):
        with pytest.raises(ValueError):
            _merge_server_options([("grpc.max_receive_message_length", bad_val)])
        with pytest.raises(ValueError):
            _merge_server_options([("grpc.max_send_message_length", bad_val)])
    for bad_opt in (
        [("", 1)],
        [("grpc.bad_bool", True)],
        [("grpc.bad_float", 1.5)],
        [("grpc.bad_none", None)],
        [("grpc.bad_overflow", 2**31)],
        [("grpc.bad_underflow", -(2**31) - 1)],
    ):
        with pytest.raises(ValueError):
            _merge_server_options(bad_opt)

    # 4) SessionLimits clamping against small transport limits.
    clamped_no_disagg = _clamp_session_limits_overrides(
        {"max_submit_bytes": 0, "max_request_bytes": 10 * 1024 * 1024},
        max_recv_bytes=1 * 1024 * 1024,
        max_send_bytes=512 * 1024,
        disagg_enabled=False,
    )
    assert clamped_no_disagg["max_submit_bytes"] < 1 * 1024 * 1024
    assert clamped_no_disagg["max_request_bytes"] < clamped_no_disagg["max_submit_bytes"]
    assert clamped_no_disagg["max_handoff_bytes"] == 0
    assert clamped_no_disagg["max_frame_bytes"] < 512 * 1024

    clamped_disagg = _clamp_session_limits_overrides(
        None,
        max_recv_bytes=1 * 1024 * 1024,
        max_send_bytes=512 * 1024,
        disagg_enabled=True,
    )
    assert 0 < clamped_disagg["max_handoff_bytes"] < clamped_disagg["max_submit_bytes"]


def test_run_stop_drains_and_cancels_inflight_before_transport_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_stop() drains, invokes cancel_inflight_for_shutdown before transport.stop, and closes control servicer."""

    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-stop-order",
            health_check_interval_s=0,
            server_impl="python",
        )
        await server.start()

        events: list[tuple[str, float]] = []
        inflight_count = 1

        monkeypatch.setattr(
            server.session_servicer, "total_inflight_handles", lambda: inflight_count
        )

        async def _fake_cancel_inflight(*, flush_timeout_s: float = 2.0) -> None:
            nonlocal inflight_count
            events.append(("cancel_inflight", flush_timeout_s))
            inflight_count = 0

        assert server._server is not None
        orig_server_stop = server._server.stop

        async def _spy_server_stop(grace: float | None = None) -> None:
            events.append(("transport_stop", float(grace or 0.0)))
            await orig_server_stop(grace=0)

        orig_control_shutdown = server.control_servicer.shutdown

        async def _spy_control_shutdown() -> None:
            events.append(("control_shutdown", 0.0))
            await orig_control_shutdown()

        monkeypatch.setattr(
            server.session_servicer,
            "cancel_inflight_for_shutdown",
            _fake_cancel_inflight,
            raising=False,
        )
        monkeypatch.setattr(server._server, "stop", _spy_server_stop)
        monkeypatch.setattr(server.control_servicer, "shutdown", _spy_control_shutdown)

        await server.stop(grace=0.6)

        assert [name for name, _ in events] == [
            "cancel_inflight",
            "transport_stop",
            "control_shutdown",
        ]
        # With grace=0.6, transport keeps reserve (~0.18s) and cancel_inflight gets the rest (~0.42s).
        assert events[0][1] == pytest.approx(0.42, abs=0.05)
        assert events[1][1] > 0.1

    run_async(_run())


def test_release_handoffs_rejects_str_bytes_and_length_mismatch() -> None:
    """ReleaseHandoffs aborts INTERNAL when backend returns str/bytes or wrong-length statuses."""

    async def _run() -> None:
        for bad_ret in (
            "released",
            b"released",
            ["released"],
            ["released", "released", "released"],
        ):
            llm = FakeLLM(disagg_backend="NIXL")

            def _bad_release(_keys: object, ret: object = bad_ret) -> object:
                return ret

            llm.release_handoffs = _bad_release
            async with _control_client(llm, "m-bad-release") as (server, ctl, _ch):
                own_id = server.capabilities.disagg.instance_id
                req = pb.control_pb2.ReleaseHandoffsRequest(
                    items=[
                        pb.disagg_pb2.HandoffKey(ctx_instance_id=own_id, disagg_request_id=1),
                        pb.disagg_pb2.HandoffKey(ctx_instance_id=own_id, disagg_request_id=2),
                    ]
                )
                await _assert_rpc_error(ctl.ReleaseHandoffs(req), grpc.StatusCode.INTERNAL)

    run_async(_run())


def test_iter_stats_ring_thread_safe_concurrent_record_and_get() -> None:
    """Concurrent record_iteration_stat from worker threads and GetIterationStats does not corrupt ring."""

    async def _run() -> None:
        llm = FakeLLM()
        async with _control_client(llm, "m-iter-lock") as (server, ctl, _ch):
            errors: list[BaseException] = []
            stop_evt = threading.Event()

            def _writer() -> None:
                try:
                    for i in range(1, 200):
                        server.control_servicer.record_iteration_stat(
                            {"iter": i, "numActiveRequests": i % 4}
                        )
                        if stop_evt.is_set():
                            break
                except BaseException as exc:
                    errors.append(exc)

            writer = threading.Thread(target=_writer)
            writer.start()
            try:
                for _ in range(30):
                    resp = await ctl.GetIterationStats(pb.control_pb2.GetIterationStatsRequest())
                    assert all(isinstance(s, pb.stats_pb2.IterationStats) for s in resp.stats)
                    await asyncio.sleep(0)
            finally:
                stop_evt.set()
                writer.join(timeout=5.0)
            assert errors == []

    run_async(_run())


def test_health_servicer_check_returns_empty_response_on_non_raising_abort() -> None:
    """EngineHealthServicer.Check returns an empty HealthCheckResponse after non-raising abort."""
    from typing import cast

    from tensorrt_llm.executor.grpc.health import EngineHealthServicer

    class _NonRaisingContext:
        def __init__(self) -> None:
            self.aborted: list[tuple[grpc.StatusCode, str]] = []

        async def abort(self, code: grpc.StatusCode, details: str) -> None:
            self.aborted.append((code, details))

    async def _run() -> None:
        servicer = EngineHealthServicer()
        ctx = _NonRaisingContext()
        resp = await servicer.Check(
            health_pb2.HealthCheckRequest(service="unknown-svc"),
            cast(grpc.aio.ServicerContext, ctx),
        )
        assert isinstance(resp, health_pb2.HealthCheckResponse)
        assert len(ctx.aborted) == 1
        assert ctx.aborted[0][0] == grpc.StatusCode.NOT_FOUND

    run_async(_run())


def test_server_startup_initial_engine_ok_idempotency_rollback_and_control_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _last_engine_ok=False at init, double-start guard, probe failure rollback, and control.shutdown()."""

    async def _run() -> None:
        # 1) _last_engine_ok starts False until first _probe_and_update_health() succeeds.
        s1 = EngineGrpcServer(
            "127.0.0.1",
            0,
            FakeLLM(),
            "m-init-ok",
            health_check_interval_s=0,
            server_impl="python",
        )
        assert s1._last_engine_ok is False
        assert s1.health_servicer.state == pb.control_pb2.HEALTH_STATE_STARTING
        await s1.start()
        try:
            assert s1._last_engine_ok is True
            assert s1.health_servicer.state == pb.control_pb2.HEALTH_STATE_SERVING
            # 2) Double start raises RuntimeError.
            with pytest.raises(RuntimeError, match="already been started"):
                await s1.start()
        finally:
            await s1.stop(grace=0.5)

        # 3) If _probe_and_update_health() raises during start(), started transport is rolled back.
        s_fail = EngineGrpcServer(
            "127.0.0.1",
            0,
            FakeLLM(),
            "m-start-rollback",
            health_check_interval_s=0,
            server_impl="python",
        )
        assert s_fail._server is not None
        rollback_stops: list[float | None] = []
        orig_stop = s_fail._server.stop

        async def _spy_stop(grace: float | None = None) -> None:
            rollback_stops.append(grace)
            await orig_stop(grace=grace)

        async def _boom_probe() -> bool:
            raise RuntimeError("startup probe boom")

        monkeypatch.setattr(s_fail._server, "stop", _spy_stop)
        monkeypatch.setattr(s_fail, "_probe_and_update_health", _boom_probe)
        with pytest.raises(RuntimeError, match="startup probe boom"):
            await s_fail.start()
        assert rollback_stops == [0]
        assert s_fail._server_started is False
        assert s_fail._started is False
        await s_fail.stop(grace=0.1)

        # 4) ControlServiceServicer.shutdown() cancels and awaits _probe_future and background tasks.
        s_ctl = EngineGrpcServer(
            "127.0.0.1",
            0,
            FakeLLM(),
            "m-ctl-shutdown",
            health_check_interval_s=0,
            server_impl="python",
        )
        probe_cancelled = False

        async def _stuck_probe() -> pb.control_pb2.HealthCheckItem:
            nonlocal probe_cancelled
            try:
                await asyncio.sleep(60.0)
                return pb.control_pb2.HealthCheckItem(name="inference_probe", ok=True, message="ok")
            except asyncio.CancelledError:
                probe_cancelled = True
                raise

        s_ctl.control_servicer._probe_future = asyncio.ensure_future(_stuck_probe())
        await asyncio.sleep(0)
        await s_ctl.stop(grace=0.2)
        assert probe_cancelled is True
        assert s_ctl.control_servicer._probe_future is None

    run_async(_run())


def test_run_stop_idle_calls_cancel_inflight_and_preserves_transport_grace_on_small_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_stop() calls cancel_inflight_for_shutdown(0.0) when idle and splits small grace with transport."""

    async def _run() -> None:
        # 1) Idle server: cancel_inflight_for_shutdown still called with flush_timeout_s=0.0.
        s_idle = EngineGrpcServer(
            "127.0.0.1",
            0,
            FakeLLM(),
            "m-idle-stop",
            health_check_interval_s=0,
            server_impl="python",
        )
        await s_idle.start()
        idle_calls: list[float] = []

        async def _spy_idle_cancel(*, flush_timeout_s: float = 2.0) -> None:
            idle_calls.append(flush_timeout_s)

        monkeypatch.setattr(
            s_idle.session_servicer,
            "cancel_inflight_for_shutdown",
            _spy_idle_cancel,
            raising=False,
        )
        await s_idle.stop(grace=1.0)
        assert idle_calls == [0.0]

        # 2) Small grace with inflight handles reserves positive budget for transport.stop().
        s_small = EngineGrpcServer(
            "127.0.0.1",
            0,
            FakeLLM(),
            "m-small-grace",
            health_check_interval_s=0,
            server_impl="python",
        )
        await s_small.start()
        assert s_small._server is not None
        recorded: list[tuple[str, float]] = []
        monkeypatch.setattr(s_small.session_servicer, "total_inflight_handles", lambda: 1)

        async def _spy_cancel(*, flush_timeout_s: float = 2.0) -> None:
            recorded.append(("cancel", flush_timeout_s))

        orig_stop = s_small._server.stop

        async def _spy_transport(grace: float | None = None) -> None:
            recorded.append(("transport", float(grace or 0.0)))
            await orig_stop(grace=0)

        monkeypatch.setattr(
            s_small.session_servicer,
            "cancel_inflight_for_shutdown",
            _spy_cancel,
            raising=False,
        )
        monkeypatch.setattr(s_small._server, "stop", _spy_transport)
        await s_small.stop(grace=0.3)
        assert recorded[0][0] == "cancel"
        assert recorded[1][0] == "transport"
        assert recorded[0][1] == pytest.approx(0.15, abs=0.03)
        assert recorded[1][1] > 0.1

    run_async(_run())


def test_engine_grpc_server_forwards_max_seq_len_counts_whole_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EngineGrpcServer forwards CapabilitiesBuilder.max_seq_len_counts_whole_sequence to SessionServiceServicer."""
    import tensorrt_llm.executor.grpc.server as server_mod

    captured_kwargs: dict[str, object] = {}
    orig_session_cls = server_mod.SessionServiceServicer

    def _capturing_session(*args: object, **kwargs: object) -> object:
        captured_kwargs.update(kwargs)
        return orig_session_cls(*args, **kwargs)

    monkeypatch.setattr(server_mod, "SessionServiceServicer", _capturing_session)
    llm = FakeLLM()
    llm.max_seq_len_counts_whole_sequence = True

    async def _run() -> None:
        srv = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-whole-seq",
            health_check_interval_s=0,
            server_impl="python",
        )
        try:
            assert srv._max_seq_len_counts_whole_sequence is True
            assert captured_kwargs.get("max_seq_len_counts_whole_sequence") is True
        finally:
            await srv.stop(grace=0.1)

    run_async(_run())


def test_lr2_01_server_clamps_capabilities_disagg_max_handoff_bytes() -> None:
    """EngineGrpcServer clamps capabilities.disagg.max_handoff_bytes to transport and max_request_bytes."""
    llm = FakeLLM(disagg_backend="NIXL")

    async def _run() -> None:
        srv = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-handoff-clamp",
            health_check_interval_s=0,
            server_impl="python",
            server_options=[("grpc.max_receive_message_length", 128 * 1024)],
        )
        try:
            assert srv.capabilities.disagg.max_handoff_bytes < 128 * 1024
            assert srv.capabilities.disagg.max_handoff_bytes > 0
            assert (
                srv.capabilities.disagg.max_handoff_bytes
                <= srv._session._limits_overrides["max_submit_bytes"]
            )
            assert (
                srv.capabilities.disagg.max_handoff_bytes
                < srv._session._limits_overrides["max_request_bytes"]
            )
        finally:
            await srv.stop(grace=0.1)

        srv_req = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-handoff-req-clamp",
            health_check_interval_s=0,
            server_impl="python",
            limits_overrides={"max_request_bytes": 4096},
        )
        try:
            assert 0 < srv_req.capabilities.disagg.max_handoff_bytes < 4096
        finally:
            await srv_req.stop(grace=0.1)

    run_async(_run())


def test_control_live_active_handoffs_sleep_readiness_and_oversized_kv_event() -> None:
    """Verify live active_handoffs refresh, sleep/wakeup readiness transitions, and oversized KV event skip."""
    llm = FakeLLM(disagg_backend="nixl", kv_events_enabled=True, enable_admin=True)
    live_handoffs = {"count": 4}
    llm.get_active_handoffs = lambda: live_handoffs["count"]

    async def _run() -> None:
        async with running_server_channel(
            llm,
            "m-ctrl-fixes",
            server_impl="python",
            admin_capabilities={
                "sleep_wakeup": True,
                "memory_status": True,
            },
            admin_api_key=_TEST_ADMIN_API_KEY,
            server_options=[("grpc.max_send_message_length", 4096)],
            health_check_interval_s=0,
        ) as (srv, ch):
            ctl = grpc_stubs.ControlServiceStub(ch)
            hlth = health_pb2_grpc.HealthStub(ch)

            # 1) Health reports active_handoffs == 0 while SERVING (per control.proto:96-98)
            #    and live count while draining; GetLoad always reports live active_handoffs.
            h1 = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
            assert h1.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert h1.active_handoffs == 0
            l1 = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
            assert l1.disagg.active_handoffs == 4

            live_handoffs["count"] = 2
            h2 = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
            assert h2.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert h2.active_handoffs == 0
            l2 = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
            assert l2.disagg.active_handoffs == 2

            # 2) Admin.sleep marks readiness NOT_SERVING (liveness stays SERVING) and
            #    _probe_and_update_health() does not overwrite parked state back to SERVING.
            await ctl.Admin(
                pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand(tags=["weights"])),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert srv.health_servicer.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING
            ready_parked = await hlth.Check(health_pb2.HealthCheckRequest(service="readiness"))
            live_parked = await hlth.Check(health_pb2.HealthCheckRequest(service="liveness"))
            assert ready_parked.status == health_pb2.HealthCheckResponse.NOT_SERVING
            assert live_parked.status == health_pb2.HealthCheckResponse.SERVING
            h_parked = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
            assert h_parked.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING
            await srv._probe_and_update_health()
            assert srv.health_servicer.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING

            # Admin.wakeup restores readiness SERVING once backend reports running.
            await ctl.Admin(
                pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand(tags=["weights"])),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert srv.health_servicer.state == pb.control_pb2.HEALTH_STATE_SERVING
            ready_awake = await hlth.Check(health_pb2.HealthCheckRequest(service="readiness"))
            assert ready_awake.status == health_pb2.HealthCheckResponse.SERVING

            # 3) Single oversized KV event (> max_send_message_length) is skipped with truncated=True
            #    instead of failing the RPC, while subsequent normal events are still delivered.
            oversized_blocks = [
                {"block_hash": i, "tokens": [1, 2, 3, 4], "cache_salt": "x" * 16}
                for i in range(400)
            ]
            await srv.control_servicer.publish_kv_events(
                [
                    {"event_id": 10, "data": {"type": "stored", "blocks": oversized_blocks}},
                    {"event_id": 11, "data": {"type": "removed", "block_hashes": [99]}},
                ]
            )
            batch = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert batch.truncated is True
            assert [int(ev.event_id) for ev in batch.events] == [11]

            # 4) Once draining, Health reports live active_handoffs (and native snapshot mirrors it).
            recorded_native: list[tuple[int, int]] = []

            class _FakeNativeTransport:
                def set_health_state(
                    self,
                    state: int,
                    *,
                    message: str = "",
                    transfer_backend: str = "",
                    active_handoffs: int = 0,
                    executor_ok: bool | None = None,
                ) -> None:
                    del message, transfer_backend, executor_ok
                    recorded_native.append((int(state), int(active_handoffs)))

                def sync_disagg_counters_to_load_snapshot(self) -> None:
                    return None

            setattr(srv, "_native_transport", _FakeNativeTransport())
            try:
                srv._sync_native_health_state(pb.control_pb2.HEALTH_STATE_SERVING)
                assert recorded_native[-1] == (pb.control_pb2.HEALTH_STATE_SERVING, 0)

                srv.session_servicer.begin_draining("draining for test")
                live_handoffs["count"] = 3
                h_drain = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
                assert h_drain.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING
                assert h_drain.active_handoffs == 3

                srv._sync_native_health_state(pb.control_pb2.HEALTH_STATE_NOT_SERVING)
                assert recorded_native[-1] == (pb.control_pb2.HEALTH_STATE_NOT_SERVING, 3)
            finally:
                setattr(srv, "_native_transport", None)

    run_async(_run())


def test_get_info_startup_metrics_single_flight_bounded_and_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GetInfo reads startup_metrics single-flight with shared deadline, no thread leak, and late cache."""
    monkeypatch.setattr(
        "tensorrt_llm.executor.grpc.control_servicer._STARTUP_METRICS_TIMEOUT_SECONDS",
        0.08,
    )

    class _SlowStartupLLM(FakeLLM):
        def __init__(self) -> None:
            self._startup_metrics_val: dict[str, object] = {}
            super().__init__()
            self.calls = 0
            self.entered = threading.Event()
            self.release = threading.Event()

        @property
        def startup_metrics(self) -> dict[str, object]:
            self.calls += 1
            self.entered.set()
            self.release.wait(timeout=5.0)
            return {"init": {"load_seconds": 0.25}}

        @startup_metrics.setter
        def startup_metrics(self, value: dict[str, object]) -> None:
            self._startup_metrics_val = value

    async def _run() -> None:
        llm = _SlowStartupLLM()
        async with _control_client(
            llm,
            "m-startup-sf",
            startup_metrics_ms={"host_init_ms": 5.0},
        ) as (_srv, ctl, _ch):
            try:
                # Two concurrent GetInfo calls share the single in-flight read and both time out
                # cleanly without spawning a second thread.
                info1, info2 = await asyncio.gather(
                    ctl.GetInfo(pb.control_pb2.GetInfoRequest()),
                    ctl.GetInfo(pb.control_pb2.GetInfoRequest()),
                )
                assert llm.calls == 1
                assert dict(info1.server.startup_metrics_ms) == {"host_init_ms": 5.0}
                assert dict(info2.server.startup_metrics_ms) == {"host_init_ms": 5.0}

                # Another GetInfo while still in-flight also must not spawn a second thread.
                info3 = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
                assert llm.calls == 1
                assert dict(info3.server.startup_metrics_ms) == {"host_init_ms": 5.0}

                # Release the slow property -> done callback caches the late result for future calls.
                llm.release.set()
                cached_ms: dict[str, float] = {}
                for _ in range(40):
                    info4 = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
                    cached_ms = dict(info4.server.startup_metrics_ms)
                    if "init.load_ms" in cached_ms:
                        break
                    await asyncio.sleep(0.01)

                assert llm.calls == 1
                assert cached_ms["host_init_ms"] == pytest.approx(5.0)
                assert cached_ms["init.load_ms"] == pytest.approx(250.0)

                # Once resolved and cached, further GetInfo calls never re-invoke the property.
                info5 = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
                assert llm.calls == 1
                assert info5.server.startup_metrics_ms["init.load_ms"] == pytest.approx(250.0)
            finally:
                llm.release.set()

    run_async(_run())


def test_admin_sleep_second_tag_failure_rolls_back_parked_tags_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a second Admin.sleep call fails, rollback restores prior parked state and parked tags."""

    async def _run() -> None:
        llm = FakeLLM(enable_admin=True)
        # Simulate a backend without get_memory_status so rollback relies on the pre-sleep snapshot.
        del llm.get_memory_status
        orig_release = llm.release

        def _flaky_release(tags: list[str] | None = None) -> None:
            if tags and "model_weights" in tags:
                raise RuntimeError("simulated second sleep failure")
            orig_release(tags)

        monkeypatch.setattr(llm, "release", _flaky_release)

        async with _control_client(
            llm,
            "m-sleep-rollback",
            admin_capabilities={"sleep_wakeup": True},
            admin_api_key=_TEST_ADMIN_API_KEY,
        ) as (srv, ctl, _ch):
            # 1) Sleep tag "kv_cache" succeeds -> parked=True, parked_tags={"kv_cache"}.
            r1 = await ctl.Admin(
                pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand(tags=["kv_cache"])),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert r1.message == "ok"
            assert srv.control_servicer.is_runtime_parked is True
            assert srv.control_servicer._runtime_parked_tags == {"kv_cache"}
            assert srv.health_servicer.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING

            # 2) Second sleep on "model_weights" raises -> rollback restores prior snapshot
            #    (still parked on {"kv_cache"}, NOT {"kv_cache", "model_weights"} and NOT unparked).
            await _assert_rpc_error(
                ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        sleep=pb.control_pb2.SleepCommand(tags=["model_weights"])
                    ),
                    metadata=_TEST_ADMIN_METADATA,
                ),
                grpc.StatusCode.INTERNAL,
            )
            assert srv.control_servicer.is_runtime_parked is True
            assert srv.control_servicer._runtime_parked_tags == {"kv_cache"}
            assert srv.health_servicer.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING

            # 3) Waking only "kv_cache" now clears all parked tags and restores SERVING.
            r3 = await ctl.Admin(
                pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand(tags=["kv_cache"])),
                metadata=_TEST_ADMIN_METADATA,
            )
            assert r3.message == "ok"
            assert srv.control_servicer.is_runtime_parked is False
            assert srv.control_servicer._runtime_parked_tags == set()
            assert srv.health_servicer.state == pb.control_pb2.HEALTH_STATE_SERVING

    run_async(_run())


def test_server_blob_quota_consistency_and_rejects_limits_override() -> None:
    """EngineGrpcServer advertises identical effective blob quota in Capabilities & SessionLimits."""
    default_host = 2 * 1024 * 1024 * 1024

    async def _run() -> None:
        llm = FakeLLM()

        # 1) limits_overrides["session_blob_quota_bytes"] raises ValueError pointing to direct kwarg.
        with pytest.raises(ValueError, match="session_blob_quota_bytes="):
            EngineGrpcServer(
                "127.0.0.1",
                0,
                llm,
                "m-bad-override",
                limits_overrides={"session_blob_quota_bytes": 12345},
                server_impl="python",
                health_check_interval_s=0,
            )

        # 2) session=0 with default host quota (2 GiB) -> both Capabilities and SessionLimits == 2 GiB.
        cases: list[tuple[int, int, int]] = [
            (0, default_host, default_host),
            (0, 0, 0),
            (64 * 1024 * 1024, 16 * 1024 * 1024, 16 * 1024 * 1024),
        ]
        for idx, (sess_q, host_q, expected_eff) in enumerate(cases):
            async with running_server_channel(
                llm,
                f"m-quota-{idx}",
                session_blob_quota_bytes=sess_q,
                host_blob_quota_bytes=host_q,
                server_impl="python",
                health_check_interval_s=0,
            ) as (srv, ch):
                assert srv.capabilities.tensor.session_blob_quota_bytes == expected_eff
                assert srv.capabilities.tensor.host_blob_quota_bytes == host_q

                sess_stub = grpc_stubs.SessionServiceStub(ch)
                call = sess_stub.Stream(timeout=10.0)
                try:
                    await call.write(
                        pb.session_pb2.ClientMessage(
                            open=pb.session_pb2.SessionOpen(
                                version=pb.common_pb2.ProtocolVersion(
                                    major=pb.PROTOCOL_MAJOR,
                                    minor=pb.PROTOCOL_MINOR,
                                ),
                                frontend_label=f"quota-check-{idx}",
                                want=pb.session_pb2.SessionPreferences(),
                            )
                        )
                    )
                    first_msg = await asyncio.wait_for(call.read(), timeout=5.0)
                    assert first_msg.WhichOneof("payload") == "accepted"
                    assert (
                        first_msg.accepted.capabilities.tensor.session_blob_quota_bytes
                        == expected_eff
                    )
                    assert first_msg.accepted.limits.session_blob_quota_bytes == expected_eff
                finally:
                    await call.done_writing()
                    call.cancel()

    run_async(_run())


def test_enable_cuda_ipc_rejects_ray_orchestrator_fail_closed() -> None:
    """EngineGrpcServer fails closed on enable_cuda_ipc=True with orchestrator_type='ray'."""

    async def _run() -> None:
        llm_ray = FakeLLM()
        llm_ray.args.orchestrator_type = "ray"

        with pytest.raises(
            ValueError, match=r'enable_cuda_ipc.*orchestrator_type="ray"'
        ) as exc_info:
            EngineGrpcServer(
                "127.0.0.1",
                0,
                llm_ray,
                "m-ray-cuda-ipc-reject",
                enable_cuda_ipc=True,
                server_impl="python",
                health_check_interval_s=0,
            )
        assert "rank 0" in str(exc_info.value)

        # Disabling CUDA IPC under Ray succeeds cleanly.
        srv_ok = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm_ray,
            "m-ray-no-cuda-ipc",
            enable_cuda_ipc=False,
            server_impl="python",
            health_check_interval_s=0,
        )
        try:
            assert srv_ok.blob_store.enable_cuda_ipc is False
        finally:
            await srv_ok.stop(grace=0.0)

    run_async(_run())


def test_run_stop_waits_for_pending_admission_work_when_no_inflight_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_stop() drains and allocates cancel flush budget for pending admission work."""

    async def _run() -> None:
        # 1) Pending admission work remains active through drain deadline -> non-zero flush_timeout_s.
        llm1 = FakeLLM()
        srv1 = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm1,
            "m-stop-pending-adm",
            health_check_interval_s=0,
            server_impl="python",
        )
        await srv1.start()

        pending_adm = True
        cancel_timeouts: list[float] = []

        monkeypatch.setattr(srv1.session_servicer, "total_inflight_handles", lambda: 0)
        monkeypatch.setattr(
            srv1.session_servicer,
            "has_pending_admission_work",
            lambda: pending_adm,
            raising=False,
        )

        async def _fake_cancel_1(*, flush_timeout_s: float = 2.0) -> None:
            nonlocal pending_adm
            cancel_timeouts.append(flush_timeout_s)
            pending_adm = False

        monkeypatch.setattr(
            srv1.session_servicer,
            "cancel_inflight_for_shutdown",
            _fake_cancel_1,
            raising=False,
        )
        await srv1.stop(grace=0.4)
        assert len(cancel_timeouts) == 1
        assert cancel_timeouts[0] > 0.1

        # 2) Pending admission work clears during drain poll -> cancel called with flush_timeout_s=0.0.
        llm2 = FakeLLM()
        srv2 = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm2,
            "m-stop-pending-adm-clears",
            health_check_interval_s=0,
            server_impl="python",
        )
        await srv2.start()

        poll_calls = 0
        cancel_timeouts_2: list[float] = []

        def _pending_clears_after_first_poll() -> bool:
            nonlocal poll_calls
            poll_calls += 1
            return poll_calls <= 2

        monkeypatch.setattr(srv2.session_servicer, "total_inflight_handles", lambda: 0)
        monkeypatch.setattr(
            srv2.session_servicer,
            "has_pending_admission_work",
            _pending_clears_after_first_poll,
            raising=False,
        )

        async def _fake_cancel_2(*, flush_timeout_s: float = 2.0) -> None:
            cancel_timeouts_2.append(flush_timeout_s)

        monkeypatch.setattr(
            srv2.session_servicer,
            "cancel_inflight_for_shutdown",
            _fake_cancel_2,
            raising=False,
        )
        await srv2.stop(grace=1.5)
        assert poll_calls >= 3
        assert cancel_timeouts_2 == [0.0]

    run_async(_run())

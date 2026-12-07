# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end gRPC tests for ControlService (all 13 RPCs) and grpc.health.v1 (P-1)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import signal
import sys
import threading
import time
import types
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

from tensorrt_llm.contracts.engine.v1 import bindings as pb  # noqa: E402
from tensorrt_llm.contracts.engine.v1 import grpc_stubs  # noqa: E402
from tensorrt_llm.executor.grpc import EngineGrpcServer  # noqa: E402
from tensorrt_llm.executor.grpc.control_servicer import (  # noqa: E402
    _convert_iteration_stat,
    _convert_kv_event,
)

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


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
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "model-a",
            instance_id="ctx-01",
            kv_event_sources=kv_sources,
            diag_info={"host_arch": "x86_64"},
            health_check_interval_s=0,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)

                # CTL-01 GetInfo
                info = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
                assert info.server.version.major == 1
                assert info.server.version.minor == 1
                assert info.capabilities.model.name == "model-a"
                assert info.capabilities.disagg.instance_id == "ctx-01"
                assert info.capabilities.mm.image_routing_version == 1  # P-3
                assert len(info.capabilities.kv.events.sources) == 1  # P-4
                assert info.server.startup_metrics_ms["py_executor.init_ms"] == pytest.approx(120.0)
                assert info.server.startup_metrics_ms["model_loader.load_ms"] == pytest.approx(
                    340.0
                )
                assert "py_executor.backend" not in info.server.startup_metrics_ms
                assert info.diag.ext_namespace == "diag"

                # CTL-02 Health (without and with 1-token internal probe)
                h1 = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
                assert h1.state == pb.control_pb2.HEALTH_STATE_SERVING
                check_names = {c.name for c in h1.checks}
                assert {"executor_loop", "adapter", "transceiver"} <= check_names

                h2 = await ctl.Health(pb.control_pb2.HealthRequest(probe=True))
                assert h2.state == pb.control_pb2.HEALTH_STATE_SERVING
                assert any(c.name == "inference_probe" and c.ok for c in h2.checks)

                # CTL-03 GetLoad (v1.1 P-2 sampled_at_unix_nanos + per_dp_rank)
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

                # CTL-04 GetKvCapacity
                kv_cap = await ctl.GetKvCapacity(pb.control_pb2.GetKvCapacityRequest())
                assert kv_cap.max_blocks == 1024
                assert kv_cap.tokens_per_block == 32
                assert kv_cap.max_tokens == 1024 * 32
                assert kv_cap.host_blocks == 256

                # CTL-05 GetIterationStats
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

                # CTL-09 GetTransceiverState
                tr = await ctl.GetTransceiverState(pb.control_pb2.GetTransceiverStateRequest())
                assert tr.state == b"\xde\xad\xbe\xef"
        finally:
            await server.stop()

    run_async(_run())


def test_control_kv_events_pull_and_subscribe() -> None:
    async def _run() -> None:
        llm = FakeLLM(kv_events_enabled=True)
        server = EngineGrpcServer("127.0.0.1", 0, llm, "model-kv", health_check_interval_s=0)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)

                # Publish 2 KV events and verify SubscribeKvEvents (CTL-06) with from_event_id.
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
                    pb.control_pb2.SubscribeKvEventsRequest(from_event_id=1)
                )
                batch1 = await stream.read()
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
                batch2 = await stream.read()
                await push_task
                assert [e.event_id for e in batch2.events] == [3]
                assert batch2.events[0].kind == pb.stats_pb2.KV_EVENT_KIND_REMOVED
                stream.cancel()

                # CTL-07 GetKvEvents (unary pull)
                pulled = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=2))
                assert len(pulled.events) == 2
        finally:
            await server.stop()

    run_async(_run())


def test_control_release_handoffs_default_unimplemented_and_custom_4_states() -> None:
    async def _run() -> None:
        # 1) Default trtllm-engine: supports_release = False -> UNIMPLEMENTED.
        llm_default = FakeLLM(disagg_backend="nixl")
        s1 = EngineGrpcServer(
            "127.0.0.1", 0, llm_default, "m1", instance_id="ctx-def", health_check_interval_s=0
        )
        await s1.start()
        try:
            async with grpc.aio.insecure_channel(s1.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await ctl.ReleaseHandoffs(
                        pb.control_pb2.ReleaseHandoffsRequest(
                            items=[
                                pb.disagg_pb2.HandoffKey(
                                    ctx_instance_id="ctx-def", disagg_request_id=1
                                )
                            ]
                        )
                    )
                assert exc_info.value.code() == grpc.StatusCode.UNIMPLEMENTED
        finally:
            await s1.stop()

        # 2) Backend implementing release_handoffs -> supports_release = True + all 4 states.
        def _release(_keys: list[tuple[str, int]]) -> list[str]:
            return ["released", "not_found", "in_transfer", "pending_cancelled"]

        llm_rel = FakeLLM(disagg_backend="nixl", release_handoffs_fn=_release)
        s2 = EngineGrpcServer(
            "127.0.0.1", 0, llm_rel, "m2", instance_id="ctx-rel", health_check_interval_s=0
        )
        await s2.start()
        try:
            async with grpc.aio.insecure_channel(s2.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                info = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
                assert info.capabilities.disagg.supports_release is True

                # Mismatched ctx_instance_id -> INVALID_ARGUMENT.
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await ctl.ReleaseHandoffs(
                        pb.control_pb2.ReleaseHandoffsRequest(
                            items=[
                                pb.disagg_pb2.HandoffKey(
                                    ctx_instance_id="wrong-inst", disagg_request_id=1
                                )
                            ]
                        )
                    )
                assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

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
        finally:
            await s2.stop()

    run_async(_run())


def test_control_lora_lifecycle_conflict_and_allowed_lora_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _run() -> None:
        llm = FakeLLM(lora_max=4)
        server = EngineGrpcServer("127.0.0.1", 0, llm, "m-lora", health_check_interval_s=0)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)

                r1 = await ctl.LoraLoad(
                    pb.control_pb2.LoraLoadRequest(
                        adapter=pb.common_pb2.LoraAdapterInfo(
                            adapter_id=7,
                            name="chat-lora",
                            path="/loras/v1",
                            format=pb.common_pb2.LORA_FORMAT_HF,
                        )
                    )
                )
                assert r1.adapter.adapter_id == 7

                # Idempotent reload with identical path succeeds.
                r1_dup = await ctl.LoraLoad(
                    pb.control_pb2.LoraLoadRequest(
                        adapter=pb.common_pb2.LoraAdapterInfo(
                            adapter_id=7, name="chat-lora", path="/loras/v1"
                        )
                    )
                )
                assert r1_dup.adapter.adapter_id == 7

                # Conflicting path for same adapter_id -> ALREADY_EXISTS.
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await ctl.LoraLoad(
                        pb.control_pb2.LoraLoadRequest(
                            adapter=pb.common_pb2.LoraAdapterInfo(
                                adapter_id=7, name="chat-lora-2", path="/loras/v2"
                            )
                        )
                    )
                assert exc_info.value.code() == grpc.StatusCode.ALREADY_EXISTS

                listed = await ctl.LoraList(pb.control_pb2.LoraListRequest())
                assert [a.adapter_id for a in listed.adapters] == [7]

                await ctl.LoraUnload(pb.control_pb2.LoraUnloadRequest(adapter_id=7))
                listed2 = await ctl.LoraList(pb.control_pb2.LoraListRequest())
                assert len(listed2.adapters) == 0

                # Path binding persists even after unload (engine keeps weights under that id).
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await ctl.LoraLoad(
                        pb.control_pb2.LoraLoadRequest(
                            adapter=pb.common_pb2.LoraAdapterInfo(
                                adapter_id=7, name="chat-lora-2", path="/loras/v2"
                            )
                        )
                    )
                assert exc_info.value.code() == grpc.StatusCode.ALREADY_EXISTS
        finally:
            await server.stop()

        # TLLM_ENGINE_GRPC_ALLOWED_LORA_DIR restricts LoraLoad paths to the allowlist root.
        lora_root = tmp_path / "loras_allowed"
        lora_ok = lora_root / "v1"
        lora_ok.mkdir(parents=True)
        outside = tmp_path / "loras_outside"
        outside.mkdir()
        escape_link = lora_root / "escape"
        escape_link.symlink_to(outside)

        monkeypatch.setenv("TLLM_ENGINE_GRPC_ALLOWED_LORA_DIR", str(lora_root))
        s_env = EngineGrpcServer(
            "127.0.0.1", 0, FakeLLM(lora_max=4), "m-lora-sandbox", health_check_interval_s=0
        )
        await s_env.start()
        try:
            async with grpc.aio.insecure_channel(s_env.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                ok_resp = await ctl.LoraLoad(
                    pb.control_pb2.LoraLoadRequest(
                        adapter=pb.common_pb2.LoraAdapterInfo(
                            adapter_id=11, name="ok-lora", path=str(lora_ok)
                        )
                    )
                )
                assert ok_resp.adapter.adapter_id == 11

                for bad_path in (str(outside), str(escape_link), "../loras_outside"):
                    with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                        await ctl.LoraLoad(
                            pb.control_pb2.LoraLoadRequest(
                                adapter=pb.common_pb2.LoraAdapterInfo(
                                    adapter_id=12, name="bad-lora", path=bad_path
                                )
                            )
                        )
                    assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        finally:
            await s_env.stop()

    run_async(_run())


def test_control_admin_all_9_subcommands_and_cap19_gating(tmp_path: Path) -> None:
    async def _run() -> None:
        # 1) All 9 Admin subcommands (including v1.1 get_memory_report) opted in -> all succeed.
        llm_all = FakeLLM(
            enable_admin=True,
            memory_reports=[{"rank": 0, "allocated_bytes": 4096, "reserved_bytes": 8192}],
        )
        prof_root = tmp_path / "profiles"
        prof_root.mkdir()
        prof_sub = prof_root / "run1"
        s_all = EngineGrpcServer(
            "127.0.0.1",
            0,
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
            allowed_profile_dir=str(prof_root),
            health_check_interval_s=0,
        )
        await s_all.start()
        try:
            async with grpc.aio.insecure_channel(s_all.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)

                r = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        start_profile=pb.control_pb2.StartProfileCommand(
                            output_dir=str(prof_sub), num_steps=5, start_step=1, activities=["cpu"]
                        )
                    )
                )
                assert r.message == "ok"

                r = await ctl.Admin(
                    pb.control_pb2.AdminRequest(stop_profile=pb.control_pb2.StopProfileCommand())
                )
                assert r.message == "ok"

                r = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        sleep=pb.control_pb2.SleepCommand(tags=["kv_cache"])
                    )
                )
                assert r.message == "ok"

                ms = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        get_memory_status=pb.control_pb2.GetMemoryStatusCommand()
                    )
                )
                assert ms.memory_status.state == pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED
                assert list(ms.memory_status.parked_tags) == ["kv_cache"]

                mr = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        get_memory_report=pb.control_pb2.GetMemoryReportCommand()
                    )
                )
                assert mr.WhichOneof("result") == "memory_report"
                assert len(mr.memory_report.reports_json) == 1
                parsed_report = json.loads(mr.memory_report.reports_json[0])
                assert parsed_report["rank"] == 0
                assert parsed_report["allocated_bytes"] == 4096

                r = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        wakeup=pb.control_pb2.WakeupCommand(tags=["kv_cache"])
                    )
                )
                assert r.message == "ok"

                r = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        update_weights=pb.control_pb2.UpdateWeightsCommand(
                            weights={"w0": "handle0"}, finalize=False
                        )
                    )
                )
                assert r.message == "ok"

                r = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
                    )
                )
                assert r.message == "ok"

                r = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        truncate_kv=pb.control_pb2.TruncateKvCommand(
                            entries=[
                                pb.control_pb2.TruncateKvEntry(
                                    prefix_tokens=[1, 2, 3, 4], num_tokens_to_keep=2
                                )
                            ]
                        )
                    )
                )
                assert r.message == "ok"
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
        finally:
            await s_all.stop()

        # 2) Admin disabled via CAP-19 -> all 9 subcommands return UNIMPLEMENTED.
        llm_none = FakeLLM(enable_admin=False)
        s_none = EngineGrpcServer("127.0.0.1", 0, llm_none, "m-noadmin", health_check_interval_s=0)
        await s_none.start()
        try:
            async with grpc.aio.insecure_channel(s_none.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                commands = [
                    pb.control_pb2.AdminRequest(start_profile=pb.control_pb2.StartProfileCommand()),
                    pb.control_pb2.AdminRequest(stop_profile=pb.control_pb2.StopProfileCommand()),
                    pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand()),
                    pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand()),
                    pb.control_pb2.AdminRequest(
                        update_weights=pb.control_pb2.UpdateWeightsCommand()
                    ),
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
                    with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                        await ctl.Admin(req)
                    assert exc_info.value.code() == grpc.StatusCode.UNIMPLEMENTED
        finally:
            await s_none.stop()

    run_async(_run())


def test_grpc_health_v1_four_service_names_mapping() -> None:
    """Verify v1.1 P-1 grpc.health.v1.Health mapping across all HealthState values."""

    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer("127.0.0.1", 0, llm, "m-health", health_check_interval_s=0)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                hstub = health_pb2_grpc.HealthStub(ch)

                async def _check_all() -> dict[str, int]:
                    res: dict[str, int] = {}
                    for svc in ("", "liveness", "readiness", "inference"):
                        resp = await hstub.Check(health_pb2.HealthCheckRequest(service=svc))
                        res[svc] = resp.status
                    return res

                S = health_pb2.HealthCheckResponse.SERVING
                NS = health_pb2.HealthCheckResponse.NOT_SERVING

                # SERVING: all 4 SERVING
                await server.health_servicer.set_state(pb.control_pb2.HEALTH_STATE_SERVING)
                assert await _check_all() == {"": S, "liveness": S, "readiness": S, "inference": S}

                # DEGRADED: all 4 SERVING
                await server.health_servicer.set_state(pb.control_pb2.HEALTH_STATE_DEGRADED)
                assert await _check_all() == {"": S, "liveness": S, "readiness": S, "inference": S}

                # STARTING: liveness SERVING, readiness/"",inference NOT_SERVING
                await server.health_servicer.set_state(pb.control_pb2.HEALTH_STATE_STARTING)
                assert await _check_all() == {
                    "": NS,
                    "liveness": S,
                    "readiness": NS,
                    "inference": NS,
                }

                # NOT_SERVING: liveness SERVING, readiness/"",inference NOT_SERVING
                await server.health_servicer.set_state(pb.control_pb2.HEALTH_STATE_NOT_SERVING)
                assert await _check_all() == {
                    "": NS,
                    "liveness": S,
                    "readiness": NS,
                    "inference": NS,
                }

                # DEAD (sticky): all 4 NOT_SERVING
                await server.health_servicer.set_state(pb.control_pb2.HEALTH_STATE_DEAD)
                assert await _check_all() == {
                    "": NS,
                    "liveness": NS,
                    "readiness": NS,
                    "inference": NS,
                }

                # Sticky check: cannot recover from DEAD back to SERVING
                await server.health_servicer.set_state(pb.control_pb2.HEALTH_STATE_SERVING)
                assert await _check_all() == {
                    "": NS,
                    "liveness": NS,
                    "readiness": NS,
                    "inference": NS,
                }

                # Unknown service -> NOT_FOUND
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await hstub.Check(health_pb2.HealthCheckRequest(service="does_not_exist"))
                assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND
        finally:
            await server.stop()

    run_async(_run())


def test_kv_events_all_blocks_cleared_and_independent_push_pull_cursors() -> None:
    """Verify all_blocks_cleared mapping, bind conflict error, and independent push/pull cursors."""

    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer("127.0.0.1", 0, llm, "m-kv", health_check_interval_s=0)
        await server.start()
        try:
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
            async with grpc.aio.insecure_channel(server.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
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
        finally:
            await server.stop()

    run_async(_run())


def test_admin_default_disabled_and_start_profile_output_dir_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CAP-19 defaults to all False even when llm has methods; start_profile.output_dir is sandboxed."""

    async def _run() -> None:
        # 1) Default EngineGrpcServer keeps all 7 AdminCapabilities False even when llm has admin methods.
        llm_default = FakeLLM(enable_admin=True)
        s_default = EngineGrpcServer(
            "127.0.0.1", 0, llm_default, "m-default", health_check_interval_s=0
        )
        await s_default.start()
        try:
            cap_admin = s_default.capabilities.admin
            assert cap_admin.profile is False
            assert cap_admin.sleep_wakeup is False
            assert cap_admin.update_weights is False
            assert cap_admin.reset_prefix_cache is False
            assert cap_admin.truncate_kv is False
            assert cap_admin.memory_status is False
            assert cap_admin.memory_report is False
            async with grpc.aio.insecure_channel(s_default.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await ctl.Admin(
                        pb.control_pb2.AdminRequest(
                            start_profile=pb.control_pb2.StartProfileCommand()
                        )
                    )
                assert exc_info.value.code() == grpc.StatusCode.UNIMPLEMENTED
        finally:
            await s_default.stop()

        # 2) profile opted in WITHOUT allowed_profile_dir: omitted output_dir succeeds, custom rejected.
        llm_no_root = FakeLLM(enable_admin=True)
        s_no_root = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm_no_root,
            "m-prof-noroot",
            admin_capabilities={"profile": True},
            health_check_interval_s=0,
        )
        await s_no_root.start()
        try:
            async with grpc.aio.insecure_channel(s_no_root.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                r = await ctl.Admin(
                    pb.control_pb2.AdminRequest(start_profile=pb.control_pb2.StartProfileCommand())
                )
                assert r.message == "ok"
                assert llm_no_root.admin_log[-1][1]["output_dir"] is None  # type: ignore[index]

                for bad_dir in ("", "   ", str(tmp_path), "sub"):
                    with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                        await ctl.Admin(
                            pb.control_pb2.AdminRequest(
                                start_profile=pb.control_pb2.StartProfileCommand(output_dir=bad_dir)
                            )
                        )
                    assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        finally:
            await s_no_root.stop()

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
        llm_env = FakeLLM(enable_admin=True)
        s_env = EngineGrpcServer("127.0.0.1", 0, llm_env, "m-prof-env", health_check_interval_s=0)
        await s_env.start()
        try:
            assert s_env.capabilities.admin.profile is True
            assert s_env.capabilities.admin.memory_status is True
            assert s_env.capabilities.admin.memory_report is True
            assert s_env.capabilities.admin.sleep_wakeup is False
            async with grpc.aio.insecure_channel(s_env.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)

                # Relative subdirectory under root is resolved and accepted.
                r = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        start_profile=pb.control_pb2.StartProfileCommand(output_dir="nested/trace")
                    )
                )
                assert r.message == "ok"
                assert llm_env.admin_log[-1][1]["output_dir"] == str(  # type: ignore[index]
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
                    with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                        await ctl.Admin(
                            pb.control_pb2.AdminRequest(
                                start_profile=pb.control_pb2.StartProfileCommand(output_dir=bad_dir)
                            )
                        )
                    assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        finally:
            await s_env.stop()

    run_async(_run())


def test_enable_shm_defaults_by_loopback_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """enable_shm defaults True on loopback, False on non-loopback, with env and explicit override."""
    from tensorrt_llm.executor.grpc.server import _is_loopback_host

    assert _is_loopback_host("127.0.0.1") is True
    assert _is_loopback_host("127.0.1.1") is True
    assert _is_loopback_host("localhost") is True
    assert _is_loopback_host("::1") is True
    assert _is_loopback_host("[::1]") is True
    assert _is_loopback_host("unix:///tmp/test.sock") is True
    assert _is_loopback_host("unix-abstract:test") is True
    assert _is_loopback_host("0.0.0.0") is False
    assert _is_loopback_host("::") is False
    assert _is_loopback_host("10.0.0.1") is False

    async def _run() -> None:
        llm = FakeLLM()
        monkeypatch.delenv("TLLM_ENGINE_GRPC_ENABLE_SHM", raising=False)

        s_loop = EngineGrpcServer("127.0.0.1", 0, llm, "m-shm-loop", health_check_interval_s=0)
        try:
            assert s_loop.blob_store.enable_shm is True
            assert pb.common_pb2.TENSOR_DELIVERY_SHM in s_loop.capabilities.tensor.deliveries
        finally:
            await s_loop.stop()

        s_any = EngineGrpcServer("0.0.0.0", 0, llm, "m-shm-any", health_check_interval_s=0)
        try:
            assert s_any.blob_store.enable_shm is False
            assert pb.common_pb2.TENSOR_DELIVERY_SHM not in s_any.capabilities.tensor.deliveries
        finally:
            await s_any.stop()

        # Env override enables SHM on non-loopback when enable_shm=None.
        monkeypatch.setenv("TLLM_ENGINE_GRPC_ENABLE_SHM", "true")
        s_env = EngineGrpcServer("0.0.0.0", 0, llm, "m-shm-env", health_check_interval_s=0)
        try:
            assert s_env.blob_store.enable_shm is True
            assert pb.common_pb2.TENSOR_DELIVERY_SHM in s_env.capabilities.tensor.deliveries
        finally:
            await s_env.stop()

        # Explicit enable_shm=False overrides env=true.
        s_exp = EngineGrpcServer(
            "127.0.0.1", 0, llm, "m-shm-exp", enable_shm=False, health_check_interval_s=0
        )
        try:
            assert s_exp.blob_store.enable_shm is False
            assert pb.common_pb2.TENSOR_DELIVERY_SHM not in s_exp.capabilities.tensor.deliveries
        finally:
            await s_exp.stop()

    run_async(_run())


def test_admin_get_memory_report_overflow_to_blob() -> None:
    """Admin get_memory_report exceeding max_inline_bytes spills into BlobStore and is fetchable."""

    async def _run() -> None:
        large_report = {
            "rank": 0,
            "allocated_bytes": 65536,
            "detail": "x" * 2048,
        }
        llm = FakeLLM(enable_admin=True, memory_reports=[large_report])
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-admin-blob",
            admin_capabilities={"memory_report": True},
            health_check_interval_s=0,
        )
        # Force inline threshold below the serialized report payload size.
        server._control._max_inline_memory_report_bytes = 1024
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                blob_stub = grpc_stubs.BlobServiceStub(ch)

                resp = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        get_memory_report=pb.control_pb2.GetMemoryReportCommand()
                    )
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
        finally:
            await server.stop()

    run_async(_run())


def test_get_transceiver_state_strict_no_disaggregated_params_json_fallback() -> None:
    """GetTransceiverState uses get_data_transceiver_state, never JSON disaggregated_params, and rejects non-bytes."""

    async def _run() -> None:
        # 1) When only get_disaggregated_params exists (no get_data_transceiver_state / get_transceiver_state),
        #    GetTransceiverState must return UNIMPLEMENTED instead of JSON-encoding disaggregated params.
        llm_missing = FakeLLM(disagg_backend="nixl")
        llm_missing.get_data_transceiver_state = None  # type: ignore[assignment]
        llm_missing._executor.get_data_transceiver_state = None  # type: ignore[assignment]
        llm_missing._executor.get_disaggregated_params = lambda: {  # type: ignore[attr-defined]
            "ctx_info_endpoint": "tcp://127.0.0.1:9900",
            "ctx_dp_rank": 0,
        }
        s1 = EngineGrpcServer("127.0.0.1", 0, llm_missing, "m-tr-none", health_check_interval_s=0)
        await s1.start()
        try:
            async with grpc.aio.insecure_channel(s1.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await ctl.GetTransceiverState(pb.control_pb2.GetTransceiverStateRequest())
                assert exc_info.value.code() == grpc.StatusCode.UNIMPLEMENTED
        finally:
            await s1.stop()

        # 2) Executor-level get_data_transceiver_state takes precedence over legacy get_transceiver_state.
        llm_exec = FakeLLM(disagg_backend="nixl")
        llm_exec.get_data_transceiver_state = None  # type: ignore[assignment]
        llm_exec._executor._transceiver_state = b"\x01\x02\x03\x04"
        llm_exec._executor.get_transceiver_state = lambda: b"\xff\xff"  # type: ignore[attr-defined]
        s2 = EngineGrpcServer("127.0.0.1", 0, llm_exec, "m-tr-exec", health_check_interval_s=0)
        await s2.start()
        try:
            async with grpc.aio.insecure_channel(s2.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                tr = await ctl.GetTransceiverState(pb.control_pb2.GetTransceiverStateRequest())
                assert tr.state == b"\x01\x02\x03\x04"
        finally:
            await s2.stop()

        # 3) Non-bytes return from get_data_transceiver_state aborts INTERNAL instead of silently stringifying.
        llm_bad = FakeLLM(disagg_backend="nixl")
        llm_bad.get_data_transceiver_state = lambda: {"not": "bytes"}  # type: ignore[assignment]
        s3 = EngineGrpcServer("127.0.0.1", 0, llm_bad, "m-tr-bad", health_check_interval_s=0)
        await s3.start()
        try:
            async with grpc.aio.insecure_channel(s3.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await ctl.GetTransceiverState(pb.control_pb2.GetTransceiverStateRequest())
                assert exc_info.value.code() == grpc.StatusCode.INTERNAL
        finally:
            await s3.stop()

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
        fake_exec_req.TruncateKVCacheRequest = _FakeTruncateReq  # type: ignore[attr-defined]
        fake_exec_pkg.request = fake_exec_req  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "tensorrt_llm.executor", fake_exec_pkg)
        monkeypatch.setitem(sys.modules, "tensorrt_llm.executor.request", fake_exec_req)

        s1 = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm_async,
            "m-admin-async",
            admin_capabilities={
                "sleep_wakeup": True,
                "update_weights": True,
                "reset_prefix_cache": True,
                "truncate_kv": True,
                "memory_status": True,
            },
            health_check_interval_s=0,
        )
        await s1.start()
        try:
            assert s1.capabilities.admin.sleep_wakeup is True
            assert s1.capabilities.admin.update_weights is True
            assert s1.capabilities.admin.reset_prefix_cache is True
            assert s1.capabilities.admin.truncate_kv is True
            async with grpc.aio.insecure_channel(s1.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)

                # Omitted tags on sleep/wakeup pass None to LLM.release/resume.
                r = await ctl.Admin(
                    pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand())
                )
                assert r.message == "ok"
                ms = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        get_memory_status=pb.control_pb2.GetMemoryStatusCommand()
                    )
                )
                assert ms.memory_status.state == pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED
                assert set(ms.memory_status.parked_tags) == {"kv_cache", "model"}

                r = await ctl.Admin(
                    pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand())
                )
                assert r.message == "ok"
                ms2 = await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        get_memory_status=pb.control_pb2.GetMemoryStatusCommand()
                    )
                )
                assert ms2.memory_status.state == pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING

                # collective_rpc dispatch for update_weights (finalize=True passes None) & reset_prefix_cache.
                await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        update_weights=pb.control_pb2.UpdateWeightsCommand(finalize=True)
                    )
                )
                await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
                    )
                )
                assert [m for m, _, _ in llm_async._executor.collective_rpc_calls] == [
                    "update_weights",
                    "reset_prefix_cache",
                ]
                assert llm_async._executor.collective_rpc_calls[0][1] == (None,)

                # resource_governor_queue dispatch for truncate_kv + out-of-range keep rejection.
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await ctl.Admin(
                        pb.control_pb2.AdminRequest(
                            truncate_kv=pb.control_pb2.TruncateKvCommand(
                                entries=[
                                    pb.control_pb2.TruncateKvEntry(
                                        prefix_tokens=[10, 20], num_tokens_to_keep=3
                                    )
                                ]
                            )
                        )
                    )
                assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

                await ctl.Admin(
                    pb.control_pb2.AdminRequest(
                        truncate_kv=pb.control_pb2.TruncateKvCommand(
                            entries=[
                                pb.control_pb2.TruncateKvEntry(
                                    prefix_tokens=[10, 20, 30, 40], num_tokens_to_keep=2
                                )
                            ]
                        )
                    )
                )
                rg_q = llm_async._executor.resource_governor_queue
                assert rg_q is not None
                assert len(rg_q.received) == 1
                enqueued = rg_q.received[0]
                assert isinstance(enqueued, _FakeTruncateReq)
                assert enqueued.messages_to_retain == [10, 20]
                assert enqueued.messages == [10, 20, 30, 40]
        finally:
            await s1.stop()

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

        llm_exec_sleep._executor.sleep = _strict_sleep  # type: ignore[attr-defined]
        llm_exec_sleep._executor.wakeup = _strict_wakeup  # type: ignore[attr-defined]

        s2 = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm_exec_sleep,
            "m-admin-exec-sleep",
            admin_capabilities={"sleep_wakeup": True, "memory_status": True},
            health_check_interval_s=0,
        )
        await s2.start()
        try:
            async with grpc.aio.insecure_channel(s2.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                r1 = await ctl.Admin(
                    pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand())
                )
                assert r1.message == "ok"
                assert len(seen_sleep_tags) == 1
                assert isinstance(seen_sleep_tags[0], list) and len(seen_sleep_tags[0]) > 0

                # Wakeup with empty tags queries parked_tags from get_memory_status (["kv_cache"]).
                r2 = await ctl.Admin(
                    pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand())
                )
                assert r2.message == "ok"
                assert seen_wakeup_tags == [["kv_cache"]]
        finally:
            await s2.stop()

    run_async(_run())


def test_dynamic_rendezvous_ticket_populates_ctx_instance_id_and_transfer_backend() -> None:
    """GetInfo dynamically refreshes CAP-15 RendezvousTicket with ctx_instance_id and transfer_backend."""

    async def _run() -> None:
        llm = FakeLLM(disagg_backend="nixl")
        ready = False

        def _get_disagg_params() -> dict[str, object]:
            if not ready:
                return {}
            return {
                "ctx_info_endpoint": ["tcp://10.0.0.1:9500", "tcp://10.0.0.1:9501"],
                "ctx_dp_rank": 3,
            }

        llm._executor.get_disaggregated_params = _get_disagg_params  # type: ignore[attr-defined]
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-rdv",
            instance_id="ctx-late-01",
            health_check_interval_s=0,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)

                info_before = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
                assert len(info_before.capabilities.disagg.rendezvous) == 0

                ready = True
                info_after = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
                rdv = list(info_after.capabilities.disagg.rendezvous)
                assert len(rdv) == 2
                for idx, ep in enumerate(("tcp://10.0.0.1:9500", "tcp://10.0.0.1:9501")):
                    assert rdv[idx].ctx_instance_id == "ctx-late-01"
                    assert rdv[idx].transfer_backend == "nixl"
                    assert rdv[idx].endpoint == ep
                    assert rdv[idx].attention_dp_rank == 3
        finally:
            await server.stop()

    run_async(_run())


def test_subscribe_kv_events_live_tail_empty_truncated_batch_and_zero_event_id() -> None:
    """SubscribeKvEvents: live tail on unset cursor, empty truncated batch, event_id=0 preserved."""

    async def _run() -> None:
        llm = FakeLLM(kv_events_enabled=True)
        server = EngineGrpcServer("127.0.0.1", 0, llm, "m-kv-live", health_check_interval_s=0)
        await server.start()
        try:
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

            async with grpc.aio.insecure_channel(server.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)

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
        finally:
            await server.stop()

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

    # 2) Invalid JSON string gracefully falls back to fallback_id.
    ev_bad = _convert_kv_event("{not-valid-json", fallback_id=77)
    assert ev_bad.event_id == 77
    assert ev_bad.kind == pb.stats_pb2.KV_EVENT_KIND_UNSPECIFIED

    # 3) Native KVCacheEvent-like object serialized via tensorrt_llm._utils.KVCacheEventSerializer.
    # Real KVCacheEventSerializer.to_json_str returns a dict; test both dict and str returns.
    class _FakeNativeKvEvent:
        def __init__(self, event_id: int = 0) -> None:
            self.event_id = event_id
            self.data = "native-payload"

    class _FakeDictSerializer:
        @staticmethod
        def to_json_str(obj: object) -> dict[str, object]:
            return {
                "event_id": getattr(obj, "event_id"),
                "window_size": 0,
                "data": {
                    "type": "updated",
                    "block_hash": 555,
                    "cache_level": {"old_value": 0, "new_value": 1},
                    "priority": {"old_value": 35, "new_value": 80},
                },
            }

    class _FakeStrSerializer:
        @staticmethod
        def to_json_str(obj: object) -> str:
            return json.dumps(
                {
                    "event_id": getattr(obj, "event_id"),
                    "window_size": 0,
                    "data": {
                        "type": "updated",
                        "block_hash": 666,
                        "cache_level": {"old_value": 1, "new_value": 2},
                        "priority": {"old_value": 40, "new_value": 90},
                    },
                }
            )

    fake_utils = types.ModuleType("tensorrt_llm._utils")
    fake_utils.KVCacheEventSerializer = _FakeDictSerializer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tensorrt_llm._utils", fake_utils)

    ev_native_dict = _convert_kv_event(_FakeNativeKvEvent(0), fallback_id=88)
    assert ev_native_dict.event_id == 0
    assert ev_native_dict.kind == pb.stats_pb2.KV_EVENT_KIND_UPDATED
    assert ev_native_dict.updated.block_hash == 555
    assert ev_native_dict.updated.cache_level.old_value == 0
    assert ev_native_dict.updated.cache_level.new_value == 1
    assert ev_native_dict.updated.priority.old_value == 35
    assert ev_native_dict.updated.priority.new_value == 80

    fake_utils.KVCacheEventSerializer = _FakeStrSerializer  # type: ignore[attr-defined]
    ev_native_str = _convert_kv_event(_FakeNativeKvEvent(7), fallback_id=89)
    assert ev_native_str.event_id == 7
    assert ev_native_str.kind == pb.stats_pb2.KV_EVENT_KIND_UPDATED
    assert ev_native_str.updated.block_hash == 666
    assert ev_native_str.updated.cache_level.old_value == 1
    assert ev_native_str.updated.cache_level.new_value == 2
    assert ev_native_str.updated.priority.old_value == 40
    assert ev_native_str.updated.priority.new_value == 90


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


def test_get_load_unset_timestamp_per_dp_rank_adp_gating_and_rank_running_sum() -> None:
    """GetLoad omits missing timestamps, gates per_dp_rank on ADP, and sums rank runningRequests."""

    async def _run() -> None:
        # 1) Attention DP disabled: per_dp_rank must stay empty even if snapshot contains ranks;
        #    missing timestampUnixNanos leaves sampled_at_unix_nanos unset.
        llm_no_adp = FakeLLM(enable_attention_dp=False)
        llm_no_adp._executor.get_kv_cache_load = lambda: {  # type: ignore[method-assign]
            "runningRequests": 5,
            "queuedRequests": 1,
            "usedKvBlocks": 20,
            "totalKvBlocks": 100,
            "ranks": [
                {"rank": 0, "runningRequests": 2},
                {"rank": 1, "runningRequests": 3},
            ],
        }
        s1 = EngineGrpcServer("127.0.0.1", 0, llm_no_adp, "m-load-noadp", health_check_interval_s=0)
        await s1.start()
        try:
            async with grpc.aio.insecure_channel(s1.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                load = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
                assert not load.HasField("sampled_at_unix_nanos")
                assert len(load.per_dp_rank) == 0
                assert load.running_requests == 5
        finally:
            await s1.stop()

        # 2) Attention DP enabled without top-level runningRequests or timestamps:
        #    running_requests sums ranks[].runningRequests and per_dp_rank timestamps stay unset.
        llm_adp = FakeLLM(enable_attention_dp=True, tp=2)
        llm_adp._executor.get_kv_cache_load = lambda: {  # type: ignore[method-assign]
            "usedKvBlocks": 50,
            "totalKvBlocks": 512,
            "ranks": [
                {"rank": 0, "runningRequests": 3, "queuedRequests": 1},
                {"rank": 1, "runningRequests": 4, "queuedRequests": 0},
            ],
        }
        s2 = EngineGrpcServer("127.0.0.1", 0, llm_adp, "m-load-adp", health_check_interval_s=0)
        await s2.start()
        try:
            async with grpc.aio.insecure_channel(s2.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                load = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
                assert not load.HasField("sampled_at_unix_nanos")
                assert load.running_requests == 7
                assert len(load.per_dp_rank) == 2
                assert not load.per_dp_rank[0].HasField("sampled_at_unix_nanos")
                assert not load.per_dp_rank[1].HasField("sampled_at_unix_nanos")
        finally:
            await s2.stop()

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
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-startup",
            startup_metrics_ms={"host_init_ms": 9.0},
            health_check_interval_s=0,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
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
        finally:
            await server.stop()

    run_async(_run())


def test_execute_probe_beam_search_result_error_and_cancellation() -> None:
    """_execute_probe sets beam params when max_beam_width>1, detects FakeResult.error, and aborts handle on cancel."""

    async def _run() -> None:
        # 1) Beam-search engine: probe passes use_beam_search=True, best_of=max_beam_width, n=1.
        llm_beam = FakeLLM(max_beam_width=4)
        s_beam = EngineGrpcServer(
            "127.0.0.1", 0, llm_beam, "m-probe-beam", health_check_interval_s=0
        )
        await s_beam.start()
        try:
            async with grpc.aio.insecure_channel(s_beam.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                h = await ctl.Health(pb.control_pb2.HealthRequest(probe=True))
                assert h.state == pb.control_pb2.HEALTH_STATE_SERVING
                assert any(c.name == "inference_probe" and c.ok for c in h.checks)
                assert len(llm_beam.submitted_calls) == 1
                sp = llm_beam.submitted_calls[0]["sampling_params"]
                assert getattr(sp, "use_beam_search", False) is True
                assert getattr(sp, "best_of", None) == 4
                assert getattr(sp, "n", None) == 1
                assert getattr(sp, "max_tokens", None) == 1
        finally:
            await s_beam.stop()

        # 2) Result with non-empty error marks inference_probe ok=False (DEGRADED) and aborts handle.
        llm_err = FakeLLM()
        created_handles: list[FakeRequestHandle] = []

        def _err_handler(_inputs: object, **_kwargs: object) -> FakeRequestHandle:
            hdl = FakeRequestHandle([FakeResult(finished=True, error="cuda oom")])
            created_handles.append(hdl)
            return hdl

        llm_err.custom_handler = _err_handler
        s_err = EngineGrpcServer("127.0.0.1", 0, llm_err, "m-probe-err", health_check_interval_s=0)
        await s_err.start()
        try:
            async with grpc.aio.insecure_channel(s_err.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                h = await ctl.Health(pb.control_pb2.HealthRequest(probe=True))
                assert h.state == pb.control_pb2.HEALTH_STATE_DEGRADED
                probe_items = [c for c in h.checks if c.name == "inference_probe"]
                assert len(probe_items) == 1
                assert probe_items[0].ok is False
                assert "cuda oom" in probe_items[0].message
                assert len(created_handles) == 1
                assert created_handles[0].aborted is True
        finally:
            await s_err.stop()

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
        s_cancel = EngineGrpcServer(
            "127.0.0.1", 0, llm_cancel, "m-probe-cancel", health_check_interval_s=0
        )
        await s_cancel.start()
        try:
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
            await s_cancel.stop()

    run_async(_run())


def test_get_iteration_stats_poll_serialization_and_session_push_forwarding() -> None:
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

        llm.get_stats = _slow_get_stats  # type: ignore[method-assign]
        server = EngineGrpcServer("127.0.0.1", 0, llm, "m-iter-lock", health_check_interval_s=0)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                sess_stub = grpc_stubs.SessionServiceStub(ch)
                ctl = grpc_stubs.ControlServiceStub(ch)

                # Open a session subscribed to iteration stats pushes.
                stream = sess_stub.Stream()
                await stream.write(
                    pb.session_pb2.ClientMessage(
                        open=pb.session_pb2.SessionOpen(
                            version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                            frontend_label="iter-sub",
                            want=pb.session_pb2.SessionPreferences(want_iteration_stats=True),
                        )
                    )
                )
                first_msg = await asyncio.wait_for(stream.read(), timeout=2.0)
                assert first_msg.WhichOneof("payload") == "accepted"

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
        finally:
            await server.stop()

    run_async(_run())


def test_engine_health_monitor_timeout_single_flight_and_cached_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EngineGrpcServer._check_engine_health times out wedged checks, avoids overlap, and caches _last_engine_ok."""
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
        llm._check_health = _wedged_health  # type: ignore[method-assign]
        monkeypatch.setattr(server_mod, "_HEALTH_CHECK_TIMEOUT_SECONDS", 0.05)

        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-wedged-health",
            health_check_interval_s=0,
            server_impl="python",
        )
        try:
            await server.start()
            # Wedged _check_health timed out -> transitioned to NOT_SERVING instead of hanging.
            assert server._last_engine_ok is False
            assert server.health_servicer.state == pb.control_pb2.HEALTH_STATE_NOT_SERVING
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
            await server.stop()

    run_async(_run())


def test_launch_engine_grpc_server_sigterm_during_model_init_cancels_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """launch_engine_grpc_server observes SIGTERM during synchronous PyTorchLLM init and shuts down cleanly."""
    import tensorrt_llm
    from tensorrt_llm.commands.serve_cli._engine_grpc import launch_engine_grpc_server

    shutdown_called = False
    start_called = False

    class _InterruptibleLLM(FakeLLM):
        def __init__(self, **_kwargs: object) -> None:
            super().__init__()
            signal.raise_signal(signal.SIGTERM)

        def shutdown(self) -> None:
            nonlocal shutdown_called
            shutdown_called = True

    orig_start = EngineGrpcServer.start

    async def _track_start(self: EngineGrpcServer) -> None:
        nonlocal start_called
        start_called = True
        await orig_start(self)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(tensorrt_llm, "LLM", _InterruptibleLLM, raising=False)
    monkeypatch.setattr(EngineGrpcServer, "start", _track_start)

    launch_engine_grpc_server(
        host="127.0.0.1",
        port=0,
        llm_args={"model": "fake-model"},
    )

    assert start_called is False
    assert shutdown_called is True
    assert signal.getsignal(signal.SIGTERM) == prev_sigterm


def test_lazy_iteration_stats_conversion_and_http2_server_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify O-4 lazy IterationStats conversion and O-6 HTTP/2 server options."""
    from tensorrt_llm.executor.grpc import control_servicer as cs
    from tensorrt_llm.executor.grpc.server import _SERVER_OPTIONS

    # Verify O-6 HTTP/2 options align with native C++ EngineGrpcServer.
    opts = dict(_SERVER_OPTIONS)
    assert opts["grpc.http2.bdp_probe"] == 1
    assert opts["grpc.http2.lookahead_bytes"] == 4 * 1024 * 1024

    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer("127.0.0.1", 0, llm, "m-lazy-stats", health_check_interval_s=0)
        await server.start()
        try:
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
            async with grpc.aio.insecure_channel(server.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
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
                call = sess_stub.Stream()
                await call.write(
                    pb.session_pb2.ClientMessage(
                        open=pb.session_pb2.SessionOpen(
                            version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                            frontend_label="stats-sub",
                            want=pb.session_pb2.SessionPreferences(want_iteration_stats=True),
                        )
                    )
                )
                acc = await call.read()
                assert acc.WhichOneof("payload") == "accepted"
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
                assert await call.read() == grpc.aio.EOF
        finally:
            await server.stop()

    run_async(_run())


def test_poll_backend_kv_events_serialization_and_nested_batch_flattening() -> None:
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

        llm.get_kv_cache_events = _slow_get_kv_events  # type: ignore[method-assign]
        server = EngineGrpcServer("127.0.0.1", 0, llm, "m-kv-poll-lock", health_check_interval_s=0)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                c1, c2 = await asyncio.gather(
                    server.control_servicer._poll_backend_kv_events(),
                    server.control_servicer._poll_backend_kv_events(),
                )
                assert max_concurrent_polls == 1
                assert sorted([c1, c2]) == [1, 3]

                pulled = await ctl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
                assert [e.event_id for e in pulled.events] == [1, 2, 3, 4]
                assert pulled.truncated is False
        finally:
            await server.stop()

    run_async(_run())


def test_admin_sleep_wakeup_and_memory_status_unimplemented_when_sleep_config_none() -> None:
    """CAP-19 and Admin RPC reject sleep, wakeup, and get_memory_status when sleep_config=None."""

    async def _run() -> None:
        llm = FakeLLM(enable_admin=True)
        llm.args.sleep_config = None
        # Attach both llm-level and executor-level sleep/wakeup methods to ensure every path
        # respects the sleep_config gate.
        llm.sleep = lambda _tags=None: None  # type: ignore[attr-defined]
        llm.wakeup = lambda _tags=None: None  # type: ignore[attr-defined]
        llm._executor.sleep = lambda _tags: None  # type: ignore[attr-defined]
        llm._executor.wakeup = lambda _tags: None  # type: ignore[attr-defined]

        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-nosleep-cfg",
            admin_capabilities={"sleep_wakeup": True, "memory_status": True},
            health_check_interval_s=0,
        )
        await server.start()
        try:
            assert server.capabilities.admin.sleep_wakeup is False
            assert server.capabilities.admin.memory_status is False

            # First verify CAP-19 rejects all three commands via ControlService.Admin.
            async with grpc.aio.insecure_channel(server.address) as ch:
                ctl = grpc_stubs.ControlServiceStub(ch)
                cmds = [
                    pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand()),
                    pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand()),
                    pb.control_pb2.AdminRequest(
                        get_memory_status=pb.control_pb2.GetMemoryStatusCommand()
                    ),
                ]
                for req in cmds:
                    with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                        await ctl.Admin(req)
                    assert exc_info.value.code() == grpc.StatusCode.UNIMPLEMENTED

                # Also verify ControlServiceServicer.Admin defense-in-depth sleep_config checks
                # directly by forcing CAP-19 flags True on the server capabilities.
                server.capabilities.admin.sleep_wakeup = True
                server.capabilities.admin.memory_status = True
                for req in cmds:
                    with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                        await ctl.Admin(req)
                    assert exc_info.value.code() == grpc.StatusCode.UNIMPLEMENTED
        finally:
            await server.stop()

    run_async(_run())


def test_draining_not_flipped_to_serving_and_stop_unstarted_python_server() -> None:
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

        s_unstarted._server.stop = _spy_server_stop  # type: ignore[method-assign]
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
        llm_start._check_health = _gated_health  # type: ignore[method-assign]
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
        llm_mon._check_health = _mon_health  # type: ignore[method-assign]
        s_mon = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm_mon,
            "m-drain-monitor",
            health_check_interval_s=0.02,
            server_impl="python",
        )
        await s_mon.start()
        try:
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
            await s_mon.stop()

    run_async(_run())


def test_stop_before_or_during_start_does_not_leak_python_or_native_transport() -> None:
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

        s_py_pre._server.start = _spy_py_pre_start  # type: ignore[method-assign]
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

        s_py_race._server.start = _gated_py_start  # type: ignore[method-assign]
        s_py_race._server.stop = _spy_py_stop  # type: ignore[method-assign]

        start_task = asyncio.create_task(s_py_race.start())
        try:
            await asyncio.wait_for(py_start_entered.wait(), timeout=2.0)
            # stop() runs while _server.start() is still awaiting (so _server_started is still False).
            await s_py_race.stop()
            assert py_stop_graces == []
            # Now let _server.start() finish: start() must observe _stopping and stop _server(grace=0).
            py_start_release.set()
            await asyncio.wait_for(start_task, timeout=2.0)
            assert py_stop_graces == [0]
            assert s_py_race._server_started is False
            assert s_py_race._health_task is None
        finally:
            py_start_release.set()
            if not start_task.done():
                await asyncio.gather(start_task, return_exceptions=True)

        # 3) Concurrent stop() while _native_transport.start() is suspended tears down _native_transport.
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
        s_nat_race._native_transport = fake_native  # type: ignore[assignment]

        nat_start_task = asyncio.create_task(s_nat_race.start())
        try:
            await asyncio.wait_for(fake_native.start_entered.wait(), timeout=2.0)
            await s_nat_race.stop(grace=1.5)
            assert fake_native.stop_graces == [1.5]
            assert fake_native.running is False
            # Letting native start() finish must observe _stopping and stop native transport again.
            fake_native.start_release.set()
            await asyncio.wait_for(nat_start_task, timeout=2.0)
            assert fake_native.started is True
            assert fake_native.running is False
            assert fake_native.stop_graces == [1.5, 0]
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
        s_nat_pre._native_transport = fake_native_pre  # type: ignore[assignment]
        await s_nat_pre.stop()
        await s_nat_pre.start()
        assert fake_native_pre.started is False
        assert fake_native_pre.running is False

    run_async(_run())

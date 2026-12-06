# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end gRPC tests for ControlService (all 13 RPCs) and grpc.health.v1 (P-1)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import grpc
import pytest
from conftest import FakeLLM, run_async
from grpc_health.v1 import health_pb2, health_pb2_grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs
from tensorrt_llm.grpc.engine import EngineGrpcServer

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
                assert info.server.startup_metrics_ms["model_load_ms"] == pytest.approx(123.4)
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
                    "sleep",
                    "get_memory_status",
                    "get_memory_report",
                    "wakeup",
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
    from tensorrt_llm.grpc.engine.server import _is_loopback_host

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


def test_lazy_iteration_stats_conversion_and_http2_server_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify O-4 lazy IterationStats conversion and O-6 HTTP/2 server options."""
    from tensorrt_llm.grpc.engine import control_servicer as cs
    from tensorrt_llm.grpc.engine.server import _SERVER_OPTIONS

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

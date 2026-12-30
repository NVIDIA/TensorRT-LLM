# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for all 14 ControlService RPCs without ZmqControlServer."""

from __future__ import annotations

import ast
import asyncio
import base64
import json
import threading
from collections import deque
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import grpc
import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.grpc import (
    DirectControlHandlerConfig,
    DirectGrpcEngineServer,
    DirectGrpcServerConfig,
    build_default_capabilities,
)
from tensorrt_llm.executor.request import GenerationRequest

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

_REPO_ROOT = Path(__file__).resolve().parents[4]


class _AsyncBidiStream(Protocol):
    async def write(self, msg: pb.session_pb2.ClientMessage) -> None: ...
    async def read(self) -> pb.session_pb2.ServerMessage: ...
    def cancel(self) -> bool: ...


def _make_probe_llm_response(client_id: int) -> LlmResponse:
    t_res = tllm.Result()
    t_res.is_final = True
    t_res.is_sequence_final = True
    t_res.output_token_ids = [[99]]
    t_res.sequence_index = 0
    t_res.decoding_iter = 1
    t_res.finish_reasons = [tllm.FinishReason.END_ID]
    py_res = PyResult(prompt_len=1, max_new_tokens=1, return_log_probs=False)
    llm_res = LlmResult(t_res, py_res, is_final=True)
    return LlmResponse(client_id, result=llm_res, client_id=client_id)


class _SampleMetaMode(Enum):
    FAST = "fast"


class _FakeEngine:
    def __init__(self) -> None:
        self.stats: deque[dict[str, object]] = deque()
        self.dropped_kv_cache_events_count = 0


class _FullControlFakeWorker:
    """Rich fake rank-0 worker implementing stats, KV events, LoRA, transceiver, and all 9 Admin ops."""

    def __init__(self) -> None:
        self.result_queue: object | None = None
        self.postproc_queues: object | None = None
        self.frontend_result_queues: object | None = None
        self.engine = _FakeEngine()
        self.llm_args = None
        self.max_seq_len = 256
        self.vocab_size = 512
        self._lock = threading.Lock()
        self._next_cid = 1
        self.kv_events: deque[dict[str, object]] = deque()
        self.transceiver_state = b"nixl-state-blob-v1"
        self.admin_calls: list[tuple[str, object]] = []
        self.memory_report_payload: list[dict[str, object]] = [
            {"rank": 0, "status": "ok", "used_mb": 128}
        ]
        self.loaded_loras: dict[int, tuple[str, str, int]] = {}
        self.probe_count = 0

    def set_result_queue(self, queue: object) -> None:
        self.result_queue = queue

    def _get_next_client_id(self) -> int:
        with self._lock:
            self._next_cid += 1
            return self._next_cid

    def _pop_result(self, _cid: int) -> None:
        return None

    def abort_request(self, _cid: int) -> None:
        return None

    def submit(self, request: GenerationRequest) -> None:
        self.probe_count += 1
        q = self.result_queue
        assert q is not None and hasattr(q, "put")
        q.put([_make_probe_llm_response(int(request.id or 0))])

    def get_kv_cache_capacity(self) -> dict[str, object]:
        return {"maxNumBlocks": 1024, "tokensPerBlock": 32, "kvEventsEnabled": True}

    def get_kv_cache_load(self) -> dict[str, object]:
        return {"usedKvBlocks": 64, "totalKvBlocks": 1024, "running_requests": 2}

    def fetch_stats(self) -> list[dict[str, object]]:
        items = list(self.engine.stats)
        self.engine.stats.clear()
        return items

    def fetch_kv_cache_events(self) -> list[dict[str, object]]:
        items = list(self.kv_events)
        self.kv_events.clear()
        return items

    def get_data_transceiver_state(self) -> bytes:
        return self.transceiver_state

    def get_openengine_discovery(self) -> dict[str, object]:
        return {
            "endpoint": "127.0.0.1:9001",
            "raw_token": b"\xde\xad\xbe\xef",
            "model_dir": Path("/models/demo"),
            "dims": (2, 4),
            "mode": _SampleMetaMode.FAST,
            "ports": {0: 9001, 1: 9002},
        }

    def get_disaggregated_params(self) -> dict[str, object] | None:
        return None

    def get_startup_metrics(self) -> dict[str, object]:
        return {"load_ms": 12.5}

    def get_engine_config(self) -> dict[str, object]:
        return {"max_batch_size": 64}

    def load_lora_adapter(self, *, adapter_id: int, name: str, path: str, format: int) -> None:
        self.loaded_loras[adapter_id] = (name, path, format)

    def unload_lora_adapter(self, *, adapter_id: int) -> None:
        self.loaded_loras.pop(adapter_id, None)

    def start_profile(
        self,
        output_dir: str | None = None,
        num_steps: int | None = None,
        start_step: int = 0,
        activities: list[str] | None = None,
        *,
        with_stack: bool = False,
        record_shapes: bool = True,
        profile_memory: bool = False,
        profile_prefix: str | None = None,
    ) -> None:
        self.admin_calls.append(
            (
                "start_profile",
                {
                    "output_dir": output_dir,
                    "num_steps": num_steps,
                    "start_step": start_step,
                    "activities": activities,
                    "with_stack": with_stack,
                    "record_shapes": record_shapes,
                    "profile_memory": profile_memory,
                    "profile_prefix": profile_prefix,
                },
            )
        )

    def stop_profile(self) -> None:
        self.admin_calls.append(("stop_profile", None))

    def sleep(self, tags: list[str]) -> None:
        self.admin_calls.append(("sleep", list(tags)))

    def wakeup(self, tags: list[str]) -> None:
        self.admin_calls.append(("wakeup", list(tags)))

    def update_weights(self, weights: dict[str, str] | None) -> None:
        self.admin_calls.append(("update_weights", weights))

    def reset_prefix_cache(self) -> None:
        self.admin_calls.append(("reset_prefix_cache", None))

    def truncate_kv_cache(self, entries: list[tuple[list[int], int]]) -> None:
        self.admin_calls.append(("truncate_kv", entries))

    def get_memory_status(self) -> dict[str, object]:
        self.admin_calls.append(("get_memory_status", None))
        return {"state": "parked", "parked_tags": ["kv_cache", "weights"]}

    def get_memory_report(self) -> list[dict[str, object]]:
        self.admin_calls.append(("get_memory_report", None))
        return list(self.memory_report_payload)


def _full_control_caps() -> pb.capabilities_pb2.Capabilities:
    caps = build_default_capabilities(vocab_size=512, max_seq_len=256)
    caps.kv.events.mode = pb.capabilities_pb2.KV_EVENTS_MODE_BOTH
    caps.metrics.iteration_stats = True
    caps.metrics.iteration_stats_max = 100
    caps.lora.preload = True
    caps.admin.profile = True
    caps.admin.sleep_wakeup = True
    caps.admin.update_weights = True
    caps.admin.reset_prefix_cache = True
    caps.admin.truncate_kv = True
    caps.admin.memory_status = True
    caps.admin.memory_report = True
    return caps


def test_direct_grpc_modules_have_zero_zmq_wire_imports() -> None:
    """All direct gRPC control/blob/disagg/lifecycle modules must not import zmq_wire."""
    grpc_dir = _REPO_ROOT / "tensorrt_llm" / "executor" / "grpc"
    for mod_name in ("blob_service.py", "control_handler.py", "disagg_handoff.py", "lifecycle.py"):
        tree = ast.parse((grpc_dir / mod_name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "zmq_wire" not in alias.name, f"{mod_name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "zmq_wire" not in mod, f"{mod_name} imports from {mod}"


@pytest.mark.asyncio
async def test_control_service_stats_kv_events_health_probe_and_transceiver(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Exercise GetInfo, Health, GetLoad, GetKvCapacity, GetIterationStats, KV events, and transceiver."""
    rm, sm = native_mods
    worker = _FullControlFakeWorker()
    cfg = DirectGrpcServerConfig(
        endpoint="127.0.0.1:0",
        control_handler_config=DirectControlHandlerConfig(
            kv_push_interval_s=0.01,
            inline_memory_report_max_bytes=256,
        ),
    )
    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, worker),
        config=cfg,
        capabilities=_full_control_caps(),
        ring_module=rm,
        service_module=sm,
    )
    srv.set_startup_metrics({"load_ms": 12.5, "total_ready_ms": 18.0})
    srv.set_transceiver_health(True, True, "nixl ready")
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            ctrl = grpc_stubs.ControlServiceStub(ch)

            # 1. GetInfo carries startup_metrics_ms.
            info = await ctrl.GetInfo(pb.control_pb2.GetInfoRequest())
            assert info.server.startup_metrics_ms["load_ms"] == pytest.approx(12.5)
            assert info.server.startup_metrics_ms["total_ready_ms"] == pytest.approx(18.0)

            # 1b. GetRuntimeMetadata covers all 4 kinds, tagged JSON types, None, and INVALID_ARGUMENT.
            meta_oe = await ctrl.GetRuntimeMetadata(
                pb.control_pb2.GetRuntimeMetadataRequest(
                    kind=pb.control_pb2.RUNTIME_METADATA_KIND_OPENENGINE_DISCOVERY
                )
            )
            assert meta_oe.HasField("json")
            oe_row = json.loads(meta_oe.json.decode("utf-8"))
            assert oe_row["endpoint"] == "127.0.0.1:9001"
            assert oe_row["raw_token"] == {
                "$trtllm_type": "bytes",
                "value": base64.b64encode(b"\xde\xad\xbe\xef").decode("ascii"),
            }
            assert oe_row["model_dir"] == {"$trtllm_type": "path", "value": "/models/demo"}
            assert oe_row["dims"] == {"$trtllm_type": "tuple", "value": [2, 4]}
            assert oe_row["mode"]["$trtllm_type"] == "enum"
            assert oe_row["mode"]["name"] == "FAST"
            assert oe_row["ports"] == {"$trtllm_type": "mapping", "value": [[0, 9001], [1, 9002]]}

            meta_disagg = await ctrl.GetRuntimeMetadata(
                pb.control_pb2.GetRuntimeMetadataRequest(
                    kind=pb.control_pb2.RUNTIME_METADATA_KIND_DISAGGREGATED_PARAMS
                )
            )
            assert not meta_disagg.HasField("json")

            meta_startup = await ctrl.GetRuntimeMetadata(
                pb.control_pb2.GetRuntimeMetadataRequest(
                    kind=pb.control_pb2.RUNTIME_METADATA_KIND_STARTUP_METRICS
                )
            )
            assert json.loads(meta_startup.json.decode("utf-8")) == {"load_ms": 12.5}

            meta_cfg = await ctrl.GetRuntimeMetadata(
                pb.control_pb2.GetRuntimeMetadataRequest(
                    kind=pb.control_pb2.RUNTIME_METADATA_KIND_ENGINE_CONFIG
                )
            )
            assert json.loads(meta_cfg.json.decode("utf-8")) == {"max_batch_size": 64}

            with pytest.raises(grpc.aio.AioRpcError) as bad_meta_exc:
                await ctrl.GetRuntimeMetadata(
                    pb.control_pb2.GetRuntimeMetadataRequest(
                        kind=pb.control_pb2.RUNTIME_METADATA_KIND_UNSPECIFIED
                    )
                )
            assert bad_meta_exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT

            # 2. Health(probe=false) includes transceiver check; Health(probe=true) runs 1-token local probe.
            h_fast = await ctrl.Health(pb.control_pb2.HealthRequest(probe=False))
            assert h_fast.state == pb.control_pb2.HEALTH_STATE_SERVING
            check_names = {c.name for c in h_fast.checks}
            assert {"executor_loop", "adapter", "transceiver"}.issubset(check_names)

            h_probe = await ctrl.Health(pb.control_pb2.HealthRequest(probe=True))
            assert h_probe.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert h_probe.active_handoffs == 0
            assert any(c.name == "probe" and c.ok for c in h_probe.checks)
            assert any(c.name == "transceiver" and c.ok for c in h_probe.checks)
            assert worker.probe_count == 1

            # 3. GetLoad & GetKvCapacity snapshots.
            cap = await ctrl.GetKvCapacity(pb.control_pb2.GetKvCapacityRequest())
            assert cap.max_blocks == 1024 and cap.tokens_per_block == 32
            load = await ctrl.GetLoad(pb.control_pb2.GetLoadRequest())
            assert load.kv_blocks_used == 64 and load.running_requests == 2

            # 4. GetIterationStats: consume=False peeks non-destructively; consume=True keeps unread tail.
            for idx in (1, 2, 3, 4):
                worker.engine.stats.append(
                    {"iter": idx, "iterLatencyMS": 1.5 * idx, "numActiveRequests": idx}
                )
            peek_resp = await ctrl.GetIterationStats(
                pb.control_pb2.GetIterationStatsRequest(consume=False, since_iter=1)
            )
            assert [r.iter for r in peek_resp.stats] == [2, 3, 4]
            assert len(worker.engine.stats) == 4  # non-destructive peek!

            cons_a = await ctrl.GetIterationStats(
                pb.control_pb2.GetIterationStatsRequest(consume=True, max_count=2)
            )
            assert [r.iter for r in cons_a.stats] == [1, 2]
            cons_b = await ctrl.GetIterationStats(
                pb.control_pb2.GetIterationStatsRequest(consume=True, max_count=2)
            )
            assert [r.iter for r in cons_b.stats] == [3, 4]
            cons_c = await ctrl.GetIterationStats(
                pb.control_pb2.GetIterationStatsRequest(consume=True)
            )
            assert list(cons_c.stats) == []

            # 5. GetKvEvents (pull) + gap truncation detection.
            worker.kv_events.append({"id": 0, "window_size": 0, "data": {"type": "created"}})
            worker.kv_events.append(
                {
                    "id": 5,  # intentional gap -> truncated=True
                    "window_size": 0,
                    "data": {"type": "removed", "block_hashes": [101, 202]},
                }
            )
            kv_pull = await ctrl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert [e.event_id for e in kv_pull.events] == [0, 5]
            assert kv_pull.truncated is True

            # 6. SubscribeKvEvents (push stream) with from_event_id replay + live event delivery.
            kv_stream = ctrl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(from_event_id=0)
            )
            first_batch = await asyncio.wait_for(kv_stream.read(), timeout=5.0)
            assert [e.event_id for e in first_batch.events] == [5]
            worker.kv_events.append({"id": 6, "window_size": 0, "data": {"type": "all_cleared"}})
            live_batch = await asyncio.wait_for(kv_stream.read(), timeout=5.0)
            assert [e.event_id for e in live_batch.events] == [6]
            assert live_batch.events[0].kind == pb.stats_pb2.KV_EVENT_KIND_ALL_CLEARED
            kv_stream.cancel()

            # 7. GetTransceiverState returns raw opaque bytes.
            tx_resp = await ctrl.GetTransceiverState(pb.control_pb2.GetTransceiverStateRequest())
            assert tx_resp.state == b"nixl-state-blob-v1"
    finally:
        srv.stop(grace_ms=500)


@pytest.mark.asyncio
async def test_control_service_lora_and_all_admin_commands_including_blob_fallback(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Verify LoRA RPCs + LoraSetChanged broadcast, StartProfile fields, and GetMemoryReport blob fallback."""
    rm, sm = native_mods
    worker = _FullControlFakeWorker()
    cfg = DirectGrpcServerConfig(
        endpoint="127.0.0.1:0",
        control_handler_config=DirectControlHandlerConfig(
            inline_memory_report_max_bytes=200,
        ),
    )
    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, worker),
        config=cfg,
        capabilities=_full_control_caps(),
        ring_module=rm,
        service_module=sm,
    )
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            sess = grpc_stubs.SessionServiceStub(ch)
            ctrl = grpc_stubs.ControlServiceStub(ch)
            blob_stub = grpc_stubs.BlobServiceStub(ch)

            # Open an active session to observe non-barrier LoraSetChanged broadcasts.
            stream = cast(_AsyncBidiStream, sess.Stream())
            await stream.write(
                pb.session_pb2.ClientMessage(
                    open=pb.session_pb2.SessionOpen(
                        version=pb.common_pb2.ProtocolVersion(major=1, minor=3),
                        frontend_label="lora-watcher",
                    )
                )
            )
            acc = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert acc.WhichOneof("payload") == "accepted"

            # 1. LoraLoad succeeds and broadcasts LoraSetChanged(added=[...]).
            load_resp = await ctrl.LoraLoad(
                pb.control_pb2.LoraLoadRequest(
                    adapter=pb.common_pb2.LoraAdapterInfo(
                        adapter_id=7,
                        name="adapter-seven",
                        path="/models/lora-7",
                        format=pb.common_pb2.LORA_FORMAT_HF,
                    )
                )
            )
            assert load_resp.adapter.adapter_id == 7
            info_after_lora = await ctrl.GetInfo(pb.control_pb2.GetInfoRequest())
            assert [a.adapter_id for a in info_after_lora.capabilities.lora.loaded] == [7]
            delta_add = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert delta_add.WhichOneof("payload") == "lora_set_changed"
            assert [a.adapter_id for a in delta_add.lora_set_changed.added] == [7]

            # Conflicting path on same adapter_id fails ALREADY_EXISTS.
            with pytest.raises(grpc.aio.AioRpcError) as conflict_exc:
                await ctrl.LoraLoad(
                    pb.control_pb2.LoraLoadRequest(
                        adapter=pb.common_pb2.LoraAdapterInfo(
                            adapter_id=7, name="adapter-seven", path="/models/other-path"
                        )
                    )
                )
            assert conflict_exc.value.code() == grpc.StatusCode.ALREADY_EXISTS

            list_resp = await ctrl.LoraList(pb.control_pb2.LoraListRequest())
            assert [a.adapter_id for a in list_resp.adapters] == [7]

            # LoraUnload broadcasts LoraSetChanged(removed=[7]) and is idempotent.
            await ctrl.LoraUnload(pb.control_pb2.LoraUnloadRequest(adapter_id=7))
            delta_rm = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert delta_rm.WhichOneof("payload") == "lora_set_changed"
            assert list(delta_rm.lora_set_changed.removed) == [7]
            await ctrl.LoraUnload(pb.control_pb2.LoraUnloadRequest(adapter_id=7))

            # 2. Admin StartProfile forwards all 8 fields (including stack/shapes/memory/prefix).
            sp_resp = await ctrl.Admin(
                pb.control_pb2.AdminRequest(
                    start_profile=pb.control_pb2.StartProfileCommand(
                        output_dir="/tmp/prof",
                        num_steps=5,
                        start_step=2,
                        activities=["cpu", "cuda"],
                        with_stack=True,
                        record_shapes=False,
                        profile_memory=True,
                        profile_prefix="rank0_",
                    )
                )
            )
            assert sp_resp.message == "ok"
            assert worker.admin_calls[-1] == (
                "start_profile",
                {
                    "output_dir": "/tmp/prof",
                    "num_steps": 5,
                    "start_step": 2,
                    "activities": ["cpu", "cuda"],
                    "with_stack": True,
                    "record_shapes": False,
                    "profile_memory": True,
                    "profile_prefix": "rank0_",
                },
            )

            # Remaining Admin commands: stop_profile, sleep/wakeup, update_weights, prefix/KV, memory_status.
            await ctrl.Admin(
                pb.control_pb2.AdminRequest(stop_profile=pb.control_pb2.StopProfileCommand())
            )
            await ctrl.Admin(
                pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand(tags=["kv_cache"]))
            )
            await ctrl.Admin(
                pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand(tags=["kv_cache"]))
            )
            await ctrl.Admin(
                pb.control_pb2.AdminRequest(
                    update_weights=pb.control_pb2.UpdateWeightsCommand(
                        weights={"w0": "h0"}, finalize=False
                    )
                )
            )
            await ctrl.Admin(
                pb.control_pb2.AdminRequest(
                    reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
                )
            )
            await ctrl.Admin(
                pb.control_pb2.AdminRequest(
                    truncate_kv=pb.control_pb2.TruncateKvCommand(
                        entries=[
                            pb.control_pb2.TruncateKvEntry(
                                prefix_tokens=[1, 2, 3], num_tokens_to_keep=2
                            )
                        ]
                    )
                )
            )
            mem_st = await ctrl.Admin(
                pb.control_pb2.AdminRequest(
                    get_memory_status=pb.control_pb2.GetMemoryStatusCommand()
                )
            )
            assert mem_st.memory_status.state == pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED
            assert list(mem_st.memory_status.parked_tags) == ["kv_cache", "weights"]

            # 3. GetMemoryReport: small payload returned inline; oversized payload uses ephemeral BlobLocation.
            rep_inline = await ctrl.Admin(
                pb.control_pb2.AdminRequest(
                    get_memory_report=pb.control_pb2.GetMemoryReportCommand()
                )
            )
            assert len(rep_inline.memory_report.reports_json) == 1
            assert not rep_inline.memory_report.HasField("blob")

            worker.memory_report_payload = [
                {"rank": r, "status": "ok", "stack": "x" * 120} for r in range(4)
            ]
            rep_blob = await ctrl.Admin(
                pb.control_pb2.AdminRequest(
                    get_memory_report=pb.control_pb2.GetMemoryReportCommand()
                )
            )
            assert not rep_blob.memory_report.reports_json
            assert rep_blob.memory_report.HasField("blob")
            assert rep_blob.memory_report.blob_session_id > 0
            assert rep_blob.memory_report.blob_ttl_ms > 0
            fetched = bytearray()
            async for chunk in blob_stub.FetchBlob(
                pb.control_pb2.FetchBlobRequest(
                    session_id=rep_blob.memory_report.blob_session_id,
                    blob_id=rep_blob.memory_report.blob.blob_id,
                )
            ):
                fetched.extend(chunk.data)
            decoded = json.loads(fetched.decode("utf-8"))
            assert len(decoded) == 4 and decoded[0]["rank"] == 0

            # 4. Disabled Admin capability returns UNIMPLEMENTED.
            caps_no_prof = _full_control_caps()
            caps_no_prof.admin.profile = False
            srv.update_capabilities(caps_no_prof)
            with pytest.raises(grpc.aio.AioRpcError) as unimpl_exc:
                await ctrl.Admin(
                    pb.control_pb2.AdminRequest(stop_profile=pb.control_pb2.StopProfileCommand())
                )
            assert unimpl_exc.value.code() == grpc.StatusCode.UNIMPLEMENTED

            stream.cancel()
    finally:
        srv.stop(grace_ms=500)


@pytest.mark.asyncio
async def test_kv_events_both_mode_pull_and_second_subscriber_deliver_to_existing(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """In BOTH mode, GetKvEvents or opening a new subscriber must not starve existing subscribers."""
    rm, sm = native_mods
    worker = _FullControlFakeWorker()
    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, worker),
        config=DirectGrpcServerConfig(
            endpoint="127.0.0.1:0",
            control_handler_config=DirectControlHandlerConfig(kv_push_interval_s=0.01),
        ),
        capabilities=_full_control_caps(),
        ring_module=rm,
        service_module=sm,
    )
    srv.start(mark_serving=True)
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            ctrl = grpc_stubs.ControlServiceStub(ch)
            worker.kv_events.append({"id": 1, "window_size": 0, "data": {"type": "created"}})
            sub_a = ctrl.SubscribeKvEvents(pb.control_pb2.SubscribeKvEventsRequest(from_event_id=0))
            b1 = await asyncio.wait_for(sub_a.read(), timeout=5.0)
            assert [e.event_id for e in b1.events] == [1]

            # Pull drains event 2 into _kv_replay_ring before the push pump sees it.
            worker.kv_events.append({"id": 2, "window_size": 0, "data": {"type": "created"}})
            pulled = await ctrl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert 2 in [e.event_id for e in pulled.events]
            b2 = await asyncio.wait_for(sub_a.read(), timeout=5.0)
            assert [e.event_id for e in b2.events] == [2]

            # Opening a second subscriber also ingests event 3; sub_a must still receive it.
            worker.kv_events.append({"id": 3, "window_size": 0, "data": {"type": "created"}})
            sub_b = ctrl.SubscribeKvEvents(pb.control_pb2.SubscribeKvEventsRequest(from_event_id=2))
            b3_b = await asyncio.wait_for(sub_b.read(), timeout=5.0)
            assert [e.event_id for e in b3_b.events] == [3]
            b3_a = await asyncio.wait_for(sub_a.read(), timeout=5.0)
            assert [e.event_id for e in b3_a.events] == [3]

            sub_a.cancel()
            sub_b.cancel()
    finally:
        srv.stop(grace_ms=500)

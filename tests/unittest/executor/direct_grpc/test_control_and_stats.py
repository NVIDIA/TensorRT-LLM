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
from types import ModuleType, SimpleNamespace
from typing import Protocol, cast

import grpc
import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.grpc import (
    DirectControlHandler,
    DirectControlHandlerConfig,
    DirectGrpcEngineServer,
    DirectGrpcServerConfig,
    build_default_capabilities,
)
from tensorrt_llm.executor.grpc.server import _apply_worker_capabilities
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


class _FullControlFakeWorker:
    """Rich fake rank-0 worker implementing stats, KV events, LoRA, transceiver, and all 9 Admin ops."""

    def __init__(self) -> None:
        self.result_queue: object | None = None
        self.postproc_queues: object | None = None
        self.frontend_result_queues: object | None = None
        self.engine = _FakeEngine()
        self.llm_args = None
        self.mapping: object | None = None
        self.max_seq_len = 256
        self.vocab_size = 512
        self._lock = threading.Lock()
        self._next_cid = 1
        self.kv_events: deque[object] = deque()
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
        items: list[dict[str, object]] = []
        while True:
            try:
                items.append(self.engine.stats.popleft())
            except IndexError:
                return items

    def fetch_kv_cache_events(self) -> list[object]:
        items: list[object] = []
        while True:
            try:
                items.append(self.kv_events.popleft())
            except IndexError:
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
    """All direct gRPC control/blob/disagg/lifecycle/server modules must not import zmq or zmq_wire."""
    grpc_dir = _REPO_ROOT / "tensorrt_llm" / "executor" / "grpc"
    for mod_name in (
        "blob_service.py",
        "control_handler.py",
        "disagg_handoff.py",
        "lifecycle.py",
        "server.py",
    ):
        tree = ast.parse((grpc_dir / mod_name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "zmq" not in alias.name, f"{mod_name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "zmq" not in mod, f"{mod_name} imports from {mod}"
                for alias in node.names:
                    assert "zmq" not in alias.name, f"{mod_name} imports {alias.name} from {mod}"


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


class _FakeKvStreamKind(Enum):
    OPENED = 1
    CLOSED = 2


class _FakeUnaryCall:
    def __init__(self, call_id: int, method: str, request_bytes: bytes) -> None:
        self.call_id = call_id
        self.method = method
        self.request_bytes = request_bytes
        self.peer = "inproc"


class _FakeKvStreamEvent:
    def __init__(
        self,
        kind: _FakeKvStreamKind,
        stream_id: int,
        *,
        has_from_event_id: bool = False,
        from_event_id: int = 0,
    ) -> None:
        self.kind = kind
        self.stream_id = stream_id
        self.has_from_event_id = has_from_event_id
        self.from_event_id = from_event_id


class _FakeControlBridge:
    def __init__(self) -> None:
        self._active = True
        self.unary_calls: list[_FakeUnaryCall] = []
        self.kv_events: list[_FakeKvStreamEvent] = []
        self.completed: dict[int, tuple[int, str, bytes]] = {}
        self.pushed_batches: list[tuple[int, bytes]] = []
        self.finished_streams: list[tuple[int, int, str]] = []

    def set_handler_active(self, active: bool) -> None:
        self._active = active

    @property
    def is_handler_active(self) -> bool:
        return self._active

    def wait_for_work(self, timeout_ms: int = 10) -> bool:
        del timeout_ms
        return bool(self.unary_calls or self.kv_events)

    def poll_unary_calls(self, max_items: int = 64) -> list[_FakeUnaryCall]:
        out = self.unary_calls[:max_items]
        del self.unary_calls[:max_items]
        return out

    def poll_kv_stream_events(self) -> list[_FakeKvStreamEvent]:
        out = list(self.kv_events)
        self.kv_events.clear()
        return out

    def complete_unary_call(
        self,
        call_id: int,
        status_code: int,
        message: str = "",
        response_bytes: bytes = b"",
    ) -> bool:
        self.completed[call_id] = (status_code, message, response_bytes)
        return True

    def push_kv_event_batch(self, stream_id: int, response_bytes: bytes) -> bool:
        self.pushed_batches.append((stream_id, response_bytes))
        return True

    def finish_kv_stream(self, stream_id: int, status_code: int = 0, message: str = "") -> None:
        self.finished_streams.append((stream_id, status_code, message))


class _FakeControlNativeServer:
    def __init__(self, bridge: _FakeControlBridge) -> None:
        self._bridge = bridge

    def control_bridge(self) -> _FakeControlBridge:
        return self._bridge

    def broadcast_lora_set_changed_bytes(self, data: bytes) -> int:
        del data
        return 0

    def push_iteration_stats_bytes(self, data: bytes) -> int:
        del data
        return 0

    @property
    def health_state(self) -> int:
        return int(pb.control_pb2.HEALTH_STATE_SERVING)


def test_apply_worker_capabilities_masks_adp_kv_events_admin_and_lora() -> None:
    """Verify attention-DP multi-rank KV masking and admin/LoRA capability masking."""
    worker_adp_tp4 = _FullControlFakeWorker()
    worker_adp_tp4.mapping = SimpleNamespace(tp_size=4, enable_attention_dp=True)
    out_adp_tp4 = _apply_worker_capabilities(worker_adp_tp4, _full_control_caps())
    assert out_adp_tp4.kv.events.mode == pb.capabilities_pb2.KV_EVENTS_MODE_NONE

    worker_adp_tp1 = _FullControlFakeWorker()
    worker_adp_tp1.mapping = SimpleNamespace(tp_size=1, enable_attention_dp=True)
    out_adp_tp1 = _apply_worker_capabilities(worker_adp_tp1, _full_control_caps())
    assert out_adp_tp1.kv.events.mode == pb.capabilities_pb2.KV_EVENTS_MODE_BOTH

    worker_tp4_no_adp = _FullControlFakeWorker()
    worker_tp4_no_adp.mapping = SimpleNamespace(tp_size=4, enable_attention_dp=False)
    out_tp4 = _apply_worker_capabilities(worker_tp4_no_adp, _full_control_caps())
    assert out_tp4.kv.events.mode == pb.capabilities_pb2.KV_EVENTS_MODE_BOTH

    minimal_worker = SimpleNamespace(
        engine=None,
        llm_args=None,
        max_seq_len=256,
        vocab_size=512,
        start_profile=lambda **_kw: None,
        stop_profile=lambda: None,
        load_lora_adapter=lambda **_kw: None,
    )
    out_min = _apply_worker_capabilities(minimal_worker, _full_control_caps())
    assert out_min.admin.profile is True
    assert out_min.admin.reset_prefix_cache is False
    assert out_min.lora.preload is False


def test_control_handler_threadless_kv_ingest_and_release_gate() -> None:
    """Threadless handler deterministically ingests fresh KV events on GetKvEvents and OPENED."""
    from tensorrt_llm.executor.grpc.disagg_handoff import DisaggHandoffConfig, DisaggHandoffManager

    worker = _FullControlFakeWorker()
    bridge = _FakeControlBridge()
    caps = _full_control_caps()
    caps.disagg.supports_release = False
    handler = DirectControlHandler(
        worker=worker,
        native_server=_FakeControlNativeServer(bridge),
        kv_stream_event_kind_enum=_FakeKvStreamKind,
        capabilities=caps,
        disagg_manager=DisaggHandoffManager(DisaggHandoffConfig(enabled=True, instance_id="ctx-0")),
    )

    # Fresh event is ingested synchronously by GetKvEvents without starting any threads.
    worker.kv_events.append({"id": 1, "window_size": 0, "data": {"type": "created"}})
    bridge.unary_calls.append(
        _FakeUnaryCall(
            1,
            "/trtllm.engine.v1.ControlService/GetKvEvents",
            pb.control_pb2.GetKvEventsRequest(max_count=10).SerializeToString(),
        )
    )
    handler.poll_once()
    code, _, raw = bridge.completed[1]
    assert code == 0
    pulled = pb.stats_pb2.KvEventBatch()
    pulled.ParseFromString(raw)
    assert [e.event_id for e in pulled.events] == [1]

    # Opening a replay subscriber ingests fresh event 2 before replaying [1, 2].
    worker.kv_events.append({"id": 2, "window_size": 0, "data": {"type": "created"}})
    bridge.kv_events.append(
        _FakeKvStreamEvent(_FakeKvStreamKind.OPENED, 10, has_from_event_id=True, from_event_id=0)
    )
    handler.poll_once()
    assert len(bridge.pushed_batches) == 1
    sid, batch_bytes = bridge.pushed_batches[0]
    assert sid == 10
    replayed = pb.stats_pb2.KvEventBatch()
    replayed.ParseFromString(batch_bytes)
    assert [e.event_id for e in replayed.events] == [1, 2]

    # ReleaseHandoffs returns UNIMPLEMENTED when Capabilities.disagg.supports_release is False.
    bridge.unary_calls.append(
        _FakeUnaryCall(
            2,
            "/trtllm.engine.v1.ControlService/ReleaseHandoffs",
            pb.control_pb2.ReleaseHandoffsRequest().SerializeToString(),
        )
    )
    handler.poll_once()
    rel_code, _, _ = bridge.completed[2]
    assert rel_code == 12


class _BlockingControlFakeWorker(_FullControlFakeWorker):
    """Worker double whose health probe and LoRA load block on threading Events."""

    def __init__(self) -> None:
        super().__init__()
        self.block_probe = False
        self.probe_started = threading.Event()
        self.probe_release = threading.Event()
        self.block_lora = False
        self.lora_started = threading.Event()
        self.lora_release = threading.Event()

    def submit(self, request: GenerationRequest) -> None:
        self.probe_count += 1
        q = self.result_queue
        assert q is not None and hasattr(q, "put")
        cid = int(request.id or 0)
        if not self.block_probe:
            q.put([_make_probe_llm_response(cid)])
            return
        self.probe_started.set()

        def _delayed() -> None:
            self.probe_release.wait(timeout=10.0)
            q.put([_make_probe_llm_response(cid)])

        threading.Thread(target=_delayed, daemon=True).start()

    def load_lora_adapter(self, *, adapter_id: int, name: str, path: str, format: int) -> None:
        if self.block_lora:
            self.lora_started.set()
            assert self.lora_release.wait(timeout=5.0)
        super().load_lora_adapter(adapter_id=adapter_id, name=name, path=path, format=format)


@pytest.mark.asyncio
async def test_health_probe_coalescing_timeout_and_lora_admin_nonblocking(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Slow Health(probe=true) coalesces on its own thread; slow LoraLoad does not block fast RPCs."""
    rm, sm = native_mods
    worker = _BlockingControlFakeWorker()
    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, worker),
        config=DirectGrpcServerConfig(endpoint="127.0.0.1:0", control_rpc_timeout_ms=2000),
        capabilities=_full_control_caps(),
        ring_module=rm,
        service_module=sm,
    )
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            ctrl = grpc_stubs.ControlServiceStub(ch)

            # 1. Two concurrent blocked probes coalesce to 1 probe, do not block GetKvEvents,
            # and time out into DEGRADED (not CANCELLED).
            worker.block_probe = True

            async def _probe_once() -> pb.control_pb2.HealthResponse:
                return await ctrl.Health(pb.control_pb2.HealthRequest(probe=True))

            h1 = asyncio.create_task(_probe_once())
            assert await asyncio.to_thread(worker.probe_started.wait, 2.0)
            h2 = asyncio.create_task(_probe_once())
            kv_fast = await asyncio.wait_for(
                ctrl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=5)), timeout=0.5
            )
            assert list(kv_fast.events) == []
            r1, r2 = await asyncio.wait_for(asyncio.gather(h1, h2), timeout=5.0)
            assert r1.state == pb.control_pb2.HEALTH_STATE_DEGRADED
            assert r2.state == pb.control_pb2.HEALTH_STATE_DEGRADED
            assert worker.probe_count == 1

            worker.block_probe = False
            worker.probe_release.set()
            r3 = await asyncio.wait_for(
                ctrl.Health(pb.control_pb2.HealthRequest(probe=True)), timeout=5.0
            )
            assert r3.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert worker.probe_count == 2

            # 2. Slow LoraLoad runs on admin thread without blocking LoraList or GetKvEvents.
            worker.block_lora = True

            async def _load_slow_lora() -> pb.control_pb2.LoraLoadResponse:
                return await ctrl.LoraLoad(
                    pb.control_pb2.LoraLoadRequest(
                        adapter=pb.common_pb2.LoraAdapterInfo(
                            adapter_id=9,
                            name="slow-lora",
                            path="/models/lora-9",
                            format=pb.common_pb2.LORA_FORMAT_HF,
                        )
                    )
                )

            lora_task = asyncio.create_task(_load_slow_lora())
            assert await asyncio.to_thread(worker.lora_started.wait, 2.0)
            lora_list = await asyncio.wait_for(
                ctrl.LoraList(pb.control_pb2.LoraListRequest()), timeout=0.5
            )
            assert list(lora_list.adapters) == []
            kv_resp = await asyncio.wait_for(
                ctrl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=5)), timeout=0.5
            )
            assert list(kv_resp.events) == []

            worker.lora_release.set()
            loaded = await asyncio.wait_for(lora_task, timeout=5.0)
            assert loaded.adapter.adapter_id == 9
            lora_list_after = await asyncio.wait_for(
                ctrl.LoraList(pb.control_pb2.LoraListRequest()), timeout=1.0
            )
            assert [a.adapter_id for a in lora_list_after.adapters] == [9]
    finally:
        worker.probe_release.set()
        worker.lora_release.set()
        srv.stop(grace_ms=500)


@pytest.mark.asyncio
async def test_unsupported_admin_and_lora_masked_without_fallbacks(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Missing worker admin/LoRA hooks are masked and never fall back to engine or private loaders."""
    rm, sm = native_mods
    worker = _FullControlFakeWorker()
    engine_reset_calls = 0
    private_lora_calls = 0

    def _spy_engine_reset() -> None:
        nonlocal engine_reset_calls
        engine_reset_calls += 1

    def _spy_private_lora(_req: object) -> None:
        nonlocal private_lora_calls
        private_lora_calls += 1

    setattr(worker.engine, "reset_prefix_cache", _spy_engine_reset)
    setattr(worker, "_load_lora_adapter", _spy_private_lora)
    setattr(worker, "reset_prefix_cache", None)
    setattr(worker, "load_lora_adapter", None)
    setattr(worker, "unload_lora_adapter", None)

    # Also verify DirectControlHandler itself refuses fallbacks even if caps claim support.
    direct_bridge = _FakeControlBridge()
    direct_handler = DirectControlHandler(
        worker=worker,
        native_server=_FakeControlNativeServer(direct_bridge),
        kv_stream_event_kind_enum=_FakeKvStreamKind,
        capabilities=_full_control_caps(),
    )
    admin_code, _, _ = direct_handler._execute_admin_bytes(
        pb.control_pb2.AdminRequest(
            reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
        ).SerializeToString()
    )
    assert admin_code == 12
    lora_code, _, _ = direct_handler._handle_lora_load(
        pb.control_pb2.LoraLoadRequest(
            adapter=pb.common_pb2.LoraAdapterInfo(
                adapter_id=7, name="a7", path="/models/lora-7", format=pb.common_pb2.LORA_FORMAT_HF
            )
        ).SerializeToString()
    )
    assert lora_code == 12
    assert engine_reset_calls == 0
    assert private_lora_calls == 0

    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, worker),
        config=DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        capabilities=_full_control_caps(),
        ring_module=rm,
        service_module=sm,
    )
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            ctrl = grpc_stubs.ControlServiceStub(ch)
            info = await ctrl.GetInfo(pb.control_pb2.GetInfoRequest())
            assert info.capabilities.admin.reset_prefix_cache is False
            assert info.capabilities.lora.preload is False

            with pytest.raises(grpc.aio.AioRpcError) as reset_exc:
                await ctrl.Admin(
                    pb.control_pb2.AdminRequest(
                        reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
                    )
                )
            assert reset_exc.value.code() == grpc.StatusCode.UNIMPLEMENTED

            with pytest.raises(grpc.aio.AioRpcError) as load_exc:
                await ctrl.LoraLoad(
                    pb.control_pb2.LoraLoadRequest(
                        adapter=pb.common_pb2.LoraAdapterInfo(
                            adapter_id=7,
                            name="a7",
                            path="/models/lora-7",
                            format=pb.common_pb2.LORA_FORMAT_HF,
                        )
                    )
                )
            assert load_exc.value.code() == grpc.StatusCode.UNIMPLEMENTED

            with pytest.raises(grpc.aio.AioRpcError) as unload_exc:
                await ctrl.LoraUnload(pb.control_pb2.LoraUnloadRequest(adapter_id=7))
            assert unload_exc.value.code() == grpc.StatusCode.UNIMPLEMENTED

            with pytest.raises(grpc.aio.AioRpcError) as list_exc:
                await ctrl.LoraList(pb.control_pb2.LoraListRequest())
            assert list_exc.value.code() == grpc.StatusCode.UNIMPLEMENTED

            assert engine_reset_calls == 0
            assert private_lora_calls == 0
    finally:
        srv.stop(grace_ms=500)


@pytest.mark.asyncio
async def test_kv_events_push_chunking_and_oversized_drop(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """KV replay and live push split within max_kv_push_batch_bytes and drop oversized events."""
    rm, sm = native_mods
    budget = 160

    def _stored_ev(eid: int, salt_len: int = 50) -> dict[str, object]:
        return {
            "id": eid,
            "window_size": 0,
            "data": {
                "type": "stored",
                "blocks": [
                    {
                        "block_hash": 1000 + eid,
                        "cache_level": 0,
                        "priority": 0,
                        "cache_salt": "s" * salt_len,
                    }
                ],
            },
        }

    worker = _FullControlFakeWorker()
    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, worker),
        config=DirectGrpcServerConfig(
            endpoint="127.0.0.1:0",
            control_handler_config=DirectControlHandlerConfig(
                kv_push_interval_s=0.01,
                max_kv_push_batch_bytes=budget,
            ),
        ),
        capabilities=_full_control_caps(),
        ring_module=rm,
        service_module=sm,
    )
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            ctrl = grpc_stubs.ControlServiceStub(ch)

            # 1. Replay splits into multiple batches with truncated=True on first batch only.
            for eid in (2, 3, 4, 5):
                worker.kv_events.append(_stored_ev(eid))
            kv_stream = ctrl.SubscribeKvEvents(
                pb.control_pb2.SubscribeKvEventsRequest(from_event_id=0)
            )
            replay_batches: list[pb.stats_pb2.KvEventBatch] = []
            replay_ids: list[int] = []
            while len(replay_ids) < 4:
                batch = await asyncio.wait_for(kv_stream.read(), timeout=5.0)
                replay_batches.append(batch)
                replay_ids.extend(int(e.event_id) for e in batch.events)
            assert replay_ids == [2, 3, 4, 5]
            assert len(replay_batches) >= 2
            assert replay_batches[0].truncated is True
            assert all(not b.truncated for b in replay_batches[1:])
            assert all(len(b.SerializeToString()) <= budget for b in replay_batches)

            # 2. Live pump splits multiple queued events within budget.
            for eid in (6, 7, 8, 9):
                worker.kv_events.append(_stored_ev(eid))
            live_batches: list[pb.stats_pb2.KvEventBatch] = []
            live_ids: list[int] = []
            while len(live_ids) < 4:
                batch = await asyncio.wait_for(kv_stream.read(), timeout=5.0)
                live_batches.append(batch)
                live_ids.extend(int(e.event_id) for e in batch.events)
            assert live_ids == [6, 7, 8, 9]
            assert len(live_batches) >= 2
            assert all(len(b.SerializeToString()) <= budget for b in live_batches)

            # 3. Single oversized event is dropped and delivers one truncated empty batch without looping.
            worker.kv_events.append(_stored_ev(10, salt_len=300))
            ov_batch = await asyncio.wait_for(kv_stream.read(), timeout=5.0)
            assert list(ov_batch.events) == []
            assert ov_batch.truncated is True

            await asyncio.sleep(0.06)
            worker.kv_events.append(_stored_ev(11))
            after_ov = await asyncio.wait_for(kv_stream.read(), timeout=5.0)
            assert [int(e.event_id) for e in after_ov.events] == [11]
            assert after_ov.truncated is True
            kv_stream.cancel()
    finally:
        srv.stop(grace_ms=500)


@pytest.mark.asyncio
async def test_kv_events_stored_block_preserves_native_lora_id(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """GetKvEvents preserves native per-block lora_id (including 0) when JSON serializer omits it."""
    rm, sm = native_mods
    worker = _FullControlFakeWorker()

    def _serialize_without_lora(raw_ev: object) -> str:
        raw_data = getattr(raw_ev, "data")
        return json.dumps(
            {
                "id": int(getattr(raw_ev, "id")),
                "window_size": int(getattr(raw_ev, "window_size")),
                "data": {
                    "type": "stored",
                    "blocks": [
                        {"block_hash": 500 + idx, "cache_level": 0, "priority": 0}
                        for idx, _ in enumerate(getattr(raw_data, "blocks"))
                    ],
                },
            }
        )

    setattr(worker, "_kv_cache_events_serializer", _serialize_without_lora)
    worker.kv_events.append(
        SimpleNamespace(
            id=0,
            window_size=0,
            data=SimpleNamespace(
                type="stored",
                blocks=[
                    SimpleNamespace(lora_id=42),
                    SimpleNamespace(lora_id=None),
                    SimpleNamespace(lora_id=0),
                ],
            ),
        )
    )
    srv = DirectGrpcEngineServer(
        worker=cast(BaseWorker, worker),
        config=DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        capabilities=_full_control_caps(),
        ring_module=rm,
        service_module=sm,
    )
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            ctrl = grpc_stubs.ControlServiceStub(ch)
            resp = await ctrl.GetKvEvents(pb.control_pb2.GetKvEventsRequest(max_count=10))
            assert len(resp.events) == 1
            blocks = resp.events[0].stored.blocks
            assert len(blocks) == 3
            assert blocks[0].HasField("lora_id") and blocks[0].lora_id == 42
            assert not blocks[1].HasField("lora_id")
            assert blocks[2].HasField("lora_id") and blocks[2].lora_id == 0
    finally:
        srv.stop(grace_ms=500)

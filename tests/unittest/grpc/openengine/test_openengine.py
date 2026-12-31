# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the OpenEngine gRPC adapter."""

import asyncio
import gc
import os
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

grpc = pytest.importorskip(  # noqa: E402
    "grpc", reason='gRPC runtime not installed (pip install "grpcio>=1.73.1,<2")'
)
pytest.importorskip("grpc_health", reason="gRPC health runtime not installed")
from grpc_health.v1 import health_pb2  # noqa: E402
from health_client import AsyncHealthStub  # noqa: E402

from tensorrt_llm.grpc.openengine.bindings import (  # noqa: E402
    SCHEMA_RELEASE,
    encoder_transfer_pb2,
    encoder_transfer_pb2_grpc,
    kv_pb2,
    openengine_pb2_grpc,
    server_pb2,
)
from tensorrt_llm.grpc.openengine.server import OpenEngineServer  # noqa: E402
from tensorrt_llm.inputs.media_io import _get_aiohttp_session  # noqa: E402

# grpc.aio starts a `_poll_wrapper` daemon thread on server start and tears it
# down only once its internal state is released, which happens after the event
# loop closes -- later than pytest-threadleak's teardown snapshot. The thread is
# grpc's to own, not this test's, so exempt the module the same way the SMG
# adapter tests do.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


def test_format_bind_address_brackets_ipv6() -> None:
    """A bare IPv6 host is bracketed; IPv4 and already-bracketed hosts are not."""
    from tensorrt_llm.grpc.openengine.server import _format_bind_address

    assert _format_bind_address("127.0.0.1", 8000) == "127.0.0.1:8000"
    assert _format_bind_address("::1", 8000) == "[::1]:8000"
    assert _format_bind_address("[::1]", 8000) == "[::1]:8000"


def test_remote_openengine_rejects_local_zmq_kv_events_before_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.llmapi import KVEventsConfig
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache

    llm = SimpleNamespace(
        args=SimpleNamespace(
            kv_cache_config=SimpleNamespace(
                kv_events_config=KVEventsConfig(enable_kv_cache_events=True)
            ),
            _enable_routing_load=False,
        ),
        _executor=SimpleNamespace(is_external_grpc_engine=True, capabilities=CapabilityCache()),
    )
    monkeypatch.setattr(grpc.aio, "server", lambda *a, **kw: pytest.fail("gRPC server created"))
    with pytest.raises(ValueError, match="enable_kv_cache_events"):
        OpenEngineServer("127.0.0.1", 0, llm, "test-model")


@pytest.mark.asyncio
async def test_remote_openengine_allows_routing_load_and_warns_on_empty_startup_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.grpc.openengine import server as server_mod
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache

    warnings: list[str] = []
    monkeypatch.setattr(server_mod.logger, "warning", warnings.append)
    load_calls = 0

    def _empty_load() -> dict[str, object]:
        nonlocal load_calls
        load_calls += 1
        return {}

    llm = SimpleNamespace(
        args=SimpleNamespace(
            kv_cache_config=None,
            cache_transceiver_config=None,
            _enable_routing_load=True,
            return_perf_metrics=False,
            enable_iter_perf_stats=False,
        ),
        _executor=SimpleNamespace(
            is_external_grpc_engine=True,
            capabilities=CapabilityCache(),
            get_kv_cache_load=_empty_load,
        ),
        input_processor=None,
        engine_dead=False,
        check_health=lambda: True,
    )
    options = {"video": {"num_frames": 6}}
    server = OpenEngineServer("127.0.0.1", 0, llm, "test-model", media_io_kwargs=options)
    try:
        assert server._inference._media_defaults == options
        await server.start()
        assert load_calls == 1
        assert any("empty KV-cache load snapshot" in msg for msg in warnings)
    finally:
        await server.stop()


def test_launch_rejects_invalid_video_options_before_model_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tensorrt_llm.grpc.openengine.server as oe_server

    monkeypatch.setattr(oe_server, "PyTorchLLM", lambda **kwargs: pytest.fail("model load"))
    with pytest.raises(ValueError, match="media_io_kwargs.video.num_frames"):
        oe_server.launch_server(
            "127.0.0.1",
            0,
            {"backend": "pytorch", "model": "test-model"},
            media_io_kwargs={"video": {"num_frames": 1.5}},
        )


@pytest.mark.parametrize("fail_stop", [False, True])
@pytest.mark.parametrize("fail_metrics", [False, True])
@pytest.mark.parametrize("first_released", [0, 1])
def test_stop_drains_both_media_pools_even_if_shutdown_fails(
    fail_stop, fail_metrics, first_released
) -> None:
    async def exercise_stop():
        loop = asyncio.get_running_loop()

        class TrackedPool(ThreadPoolExecutor):
            def __init__(self) -> None:
                super().__init__(max_workers=1)
                self.shutdown_started = asyncio.Event()

            def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
                loop.call_soon_threadsafe(self.shutdown_started.set)
                super().shutdown(wait=wait, cancel_futures=cancel_futures)

        server = OpenEngineServer.__new__(OpenEngineServer)
        server._server = SimpleNamespace(
            stop=AsyncMock(side_effect=RuntimeError("stop failed") if fail_stop else None)
        )
        server._health = SimpleNamespace(enter_graceful_shutdown=AsyncMock())
        server._health_task = None
        drain_started = asyncio.Event()
        allow_drain = asyncio.Event()

        async def drain_encoder_cleanup():
            drain_started.set()
            await allow_drain.wait()

        profiles = SimpleNamespace(wait_for_switch=AsyncMock())
        server._inference = SimpleNamespace(
            drain_encoder_cleanup=drain_encoder_cleanup, worker_profiles=profiles
        )
        server._metrics = SimpleNamespace(
            stop=AsyncMock(side_effect=RuntimeError("metrics failed") if fail_metrics else None)
        )
        server._input_executor = TrackedPool()
        server._media_executor = TrackedPool()
        pools = (server._input_executor, server._media_executor)
        started = [threading.Event(), threading.Event()]
        release = [threading.Event(), threading.Event()]

        def work(index: int) -> None:
            started[index].set()
            assert release[index].wait(10)

        futures = [pool.submit(work, index) for index, pool in enumerate(pools)]
        stop_task = None
        media_session = None
        try:
            media_session = await _get_aiohttp_session()
            for event in started:
                assert await asyncio.to_thread(event.wait, 5)
            stop_task = asyncio.create_task(server.stop(grace=0))
            await asyncio.wait_for(drain_started.wait(), 5)
            assert not any(pool.shutdown_started.is_set() for pool in pools)
            allow_drain.set()
            await asyncio.wait_for(
                asyncio.gather(*(pool.shutdown_started.wait() for pool in pools)), 5
            )
            done, _ = await asyncio.wait({stop_task}, timeout=0.05)
            assert not done
            release[first_released].set()
            await asyncio.to_thread(futures[first_released].result, 5)
            done, _ = await asyncio.wait({stop_task}, timeout=0.05)
            assert not done
            release[1 - first_released].set()
            if fail_stop or fail_metrics:
                message = "metrics failed" if fail_metrics else "stop failed"
                with pytest.raises(RuntimeError, match=message):
                    await asyncio.wait_for(stop_task, 5)
            else:
                await asyncio.wait_for(stop_task, 5)
            assert media_session.closed
            assert all(future.done() for future in futures)
            for future in futures:
                future.result()
        finally:
            allow_drain.set()
            for event in release:
                event.set()
            if stop_task is not None:
                await asyncio.wait_for(asyncio.gather(stop_task, return_exceptions=True), 5)
            for pool in pools:
                await asyncio.to_thread(pool.shutdown)
            if media_session is not None:
                await media_session.close()
        assert server._stopping
        profiles.wait_for_switch.assert_awaited_once()
        server._metrics.stop.assert_awaited_once()
        server._health.enter_graceful_shutdown.assert_awaited_once()
        for pool in pools:
            with pytest.raises(RuntimeError, match="shutdown"):
                pool.submit(lambda: None)

    asyncio.run(exercise_stop())


def test_openengine_server_serves_the_control_contract() -> None:
    """The server binds, attaches Control, answers, and shuts down cleanly.

    Exercises TRT-LLM's lifecycle around the servicer -- port-zero resolution,
    startup, reachability, graceful stop -- and that Control is wired in and
    answering rather than falling through to the generated base.
    """
    llm = SimpleNamespace(
        engine_dead=False,
        args=SimpleNamespace(
            max_seq_len=2048,
            max_batch_size=8,
            max_num_tokens=2048,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            context_parallel_size=1,
            guided_decoding_backend=None,
            reasoning_parser=None,
            kv_cache_config=SimpleNamespace(tokens_per_block=32),
        ),
        llm_id="test-instance",
        tokenizer=object(),
        check_health=lambda: True,
    )

    async def exercise_server() -> None:
        server = OpenEngineServer(host="127.0.0.1", port=0, llm=llm, model="test-model")
        # port=0 must be replaced by the kernel-assigned port, or nothing
        # downstream (including this test's channel) can reach the server.
        assert server.port != 0

        await server.start()
        with pytest.raises(RuntimeError, match="Failed to bind"):
            OpenEngineServer(host="127.0.0.1", port=server.port, llm=llm, model="test-model")
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{server.port}")
        try:
            control = openengine_pb2_grpc.ControlStub(channel)
            info = await control.GetServerInfo(server_pb2.GetServerInfoRequest(), timeout=5)
            assert info.engine_name == "tensorrt_llm"
            sources = await control.GetKvEventSources(kv_pb2.GetKvEventSourcesRequest(), timeout=5)
            assert list(sources.sources) == []
            with pytest.raises(grpc.aio.AioRpcError) as error:
                async for _ in control.SubscribeKvEvents(
                    kv_pb2.SubscribeKvEventsRequest(), timeout=5
                ):
                    pass
            assert error.value.code() == grpc.StatusCode.UNIMPLEMENTED
            assert info.schema_revision == 1
            assert info.minimum_client_revision == 1
            assert info.schema_release == SCHEMA_RELEASE == "b7001e32713d4b8abc70d49dd1be6113"
            transfers = []
            inference = server._control._inference
            inference.encoder_role = "encode"
            inference._encoder_cleanup_tasks = set()
            inference._encoder_cache = SimpleNamespace(
                transfer=lambda cache, destination: transfers.append((cache, destination)),
                close=lambda: None,
            )
            from tensorrt_llm._torch.disaggregation.encoder_output import EncodedMediaRef

            reference = EncodedMediaRef(b"\x00\xffreference")
            peer = encoder_transfer_pb2_grpc.EncoderTransferStub(channel)
            await peer.Transfer(
                encoder_transfer_pb2.TransferEncoderCacheRequest(
                    reference=reference.opaque_state, destination=b"destination"
                ),
                timeout=5,
            )
            assert transfers == [(reference, b"destination")]
        finally:
            await channel.close()
            await server.stop(grace=0)

    asyncio.run(exercise_server())


def test_health_and_control_are_reachable_on_pod_address() -> None:
    """The shared listener accepts Pod-IP probes and control calls on one port."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
            route.connect(("192.0.2.1", 9))
            pod_ip = route.getsockname()[0]
    except OSError:
        pytest.skip("No non-loopback IPv4 route is available")
    if pod_ip.startswith("127."):
        pytest.skip("No non-loopback IPv4 address is available")

    llm = SimpleNamespace(
        engine_dead=False,
        args=SimpleNamespace(guided_decoding_backend=None),
        llm_id="test-instance",
        tokenizer=None,
        check_health=lambda: True,
    )

    async def exercise_server() -> None:
        server = OpenEngineServer("0.0.0.0", 0, llm, "test-model")
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"{pod_ip}:{server.port}") as channel:
                health = AsyncHealthStub(channel)
                response = await health.Check(
                    health_pb2.HealthCheckRequest(service="inference"), timeout=5
                )
                assert response.status == health_pb2.HealthCheckResponse.SERVING
                control = openengine_pb2_grpc.ControlStub(channel)
                sources = await control.GetKvEventSources(
                    kv_pb2.GetKvEventSourcesRequest(), timeout=5
                )
                assert list(sources.sources) == []
        finally:
            await server.stop(grace=0)

    asyncio.run(exercise_server())


def test_standard_grpc_health_check_and_watch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Readiness changes reach both RPCs without changing server liveness."""
    import tensorrt_llm.grpc.openengine.server as oe_server

    monkeypatch.setattr(oe_server, "_HEALTH_CHECK_INTERVAL_SECONDS", 0.01)
    engine = {"healthy": False}
    llm = SimpleNamespace(
        engine_dead=False,
        args=SimpleNamespace(guided_decoding_backend=None),
        llm_id="test-instance",
        tokenizer=None,
        check_health=lambda: engine["healthy"],
    )

    async def exercise_server() -> None:
        server = OpenEngineServer("127.0.0.1", 0, llm, "test-model")
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{server.port}") as channel:
                health = AsyncHealthStub(channel)

                async def check(service: str) -> int:
                    response = await health.Check(
                        health_pb2.HealthCheckRequest(service=service), timeout=5
                    )
                    return response.status

                assert await check("liveness") == health_pb2.HealthCheckResponse.SERVING
                assert await check("inference") == health_pb2.HealthCheckResponse.NOT_SERVING
                assert await check("") == health_pb2.HealthCheckResponse.NOT_SERVING
                with pytest.raises(grpc.aio.AioRpcError) as unknown:
                    await check("unknown")
                assert unknown.value.code() == grpc.StatusCode.NOT_FOUND
                unknown_stream = health.Watch(health_pb2.HealthCheckRequest(service="unknown"))
                try:
                    assert (
                        await asyncio.wait_for(unknown_stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.SERVICE_UNKNOWN
                finally:
                    unknown_stream.cancel()

                stream = health.Watch(health_pb2.HealthCheckRequest(service="inference"))
                remaining_stream = health.Watch(health_pb2.HealthCheckRequest(service="inference"))
                try:
                    initial = await asyncio.wait_for(stream.read(), 5)
                    assert initial.status == health_pb2.HealthCheckResponse.NOT_SERVING
                    remaining_initial = await asyncio.wait_for(remaining_stream.read(), 5)
                    assert remaining_initial.status == initial.status

                    engine["healthy"] = True
                    serving = await asyncio.wait_for(stream.read(), 5)
                    assert serving.status == health_pb2.HealthCheckResponse.SERVING
                    assert (
                        await asyncio.wait_for(remaining_stream.read(), 5)
                    ).status == serving.status
                    assert await check("inference") == serving.status
                    assert await check("") == serving.status

                    stream.cancel()
                    assert await asyncio.wait_for(stream.code(), 5) == grpc.StatusCode.CANCELLED
                    engine["healthy"] = False
                    unavailable = await asyncio.wait_for(remaining_stream.read(), 5)
                    assert unavailable.status == health_pb2.HealthCheckResponse.NOT_SERVING
                    assert await check("inference") == unavailable.status
                    assert await check("") == unavailable.status
                    assert await check("liveness") == health_pb2.HealthCheckResponse.SERVING
                finally:
                    stream.cancel()
                    remaining_stream.cancel()
        finally:
            await server.stop(grace=0)

    asyncio.run(exercise_server())


def test_standard_grpc_health_watch_reports_shutdown() -> None:
    """Shutdown withdraws inference and finishes watchers without failing liveness."""
    llm = SimpleNamespace(
        engine_dead=False,
        args=SimpleNamespace(guided_decoding_backend=None),
        llm_id="test-instance",
        tokenizer=None,
        check_health=lambda: True,
    )

    async def exercise_server() -> None:
        server = OpenEngineServer("127.0.0.1", 0, llm, "test-model")
        await server.start()
        stop_task = None
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{server.port}") as channel:
                health = AsyncHealthStub(channel)
                liveness = health.Watch(health_pb2.HealthCheckRequest(service="liveness"))
                inference = health.Watch(health_pb2.HealthCheckRequest(service="inference"))
                for stream in (liveness, inference):
                    assert (
                        await asyncio.wait_for(stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.SERVING

                stop_task = asyncio.create_task(server.stop(grace=10))
                assert (
                    await asyncio.wait_for(inference.read(), 5)
                ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                assert await asyncio.wait_for(inference.read(), 5) is grpc.aio.EOF
                assert await asyncio.wait_for(liveness.read(), 5) is grpc.aio.EOF
                await asyncio.wait_for(stop_task, 5)
        finally:
            if stop_task is None:
                await server.stop(grace=0)
            elif not stop_task.done():
                await server.stop(grace=0)
                await stop_task

    asyncio.run(exercise_server())


def test_inference_health_timeout_does_not_start_overlapping_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled predicate withdraws readiness without accumulating worker threads."""
    import tensorrt_llm.grpc.openengine.server as oe_server

    monkeypatch.setattr(oe_server, "_HEALTH_CHECK_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(oe_server, "_HEALTH_CHECK_TIMEOUT_SECONDS", 0.05)
    release = threading.Event()
    calls = []

    def check_health() -> bool:
        calls.append(1)
        if len(calls) > 1:
            release.wait(5)
        return True

    llm = SimpleNamespace(
        engine_dead=False,
        args=SimpleNamespace(guided_decoding_backend=None),
        llm_id="test-instance",
        tokenizer=None,
        check_health=check_health,
    )

    async def exercise_server() -> None:
        server = OpenEngineServer("127.0.0.1", 0, llm, "test-model")
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{server.port}") as channel:
                health = AsyncHealthStub(channel)
                inference = health_pb2.HealthCheckRequest(service="inference")
                stream = health.Watch(inference)
                try:
                    assert (
                        await asyncio.wait_for(stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.SERVING
                    assert (
                        await asyncio.wait_for(stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                    assert (
                        await health.Check(inference, timeout=5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                    assert (
                        await health.Check(
                            health_pb2.HealthCheckRequest(service="liveness"), timeout=5
                        )
                    ).status == health_pb2.HealthCheckResponse.SERVING
                    await asyncio.sleep(0.1)
                    assert len(calls) == 2
                    release.set()
                    assert (
                        await asyncio.wait_for(stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.SERVING
                finally:
                    stream.cancel()
        finally:
            release.set()
            await server.stop(grace=0)

    asyncio.run(exercise_server())


@pytest.mark.parametrize("fatal_field", ["_fatal_error", "_engine_dead"])
def test_fatal_engine_failure_fails_liveness_after_temporary_unavailability(
    monkeypatch: pytest.MonkeyPatch, fatal_field: str
) -> None:
    """Only a sticky fatal error fails liveness; temporary readiness can recover."""
    import tensorrt_llm.grpc.openengine.server as oe_server

    monkeypatch.setattr(oe_server, "_HEALTH_CHECK_INTERVAL_SECONDS", 0.01)
    engine = {"healthy": True}
    executor = SimpleNamespace(_fatal_error=None, _engine_dead=False)

    class EngineFailureLLM:
        """LLM double whose engine_dead derives from the executor's two fatal fields."""

        args = SimpleNamespace(guided_decoding_backend=None)
        llm_id = "test-instance"
        tokenizer = None

        def check_health(self) -> bool:
            return engine["healthy"] and executor._fatal_error is None

        @property
        def engine_dead(self) -> bool:
            return executor._fatal_error is not None or bool(executor._engine_dead)

    llm = EngineFailureLLM()

    async def exercise_server() -> None:
        server = OpenEngineServer("127.0.0.1", 0, llm, "test-model")
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{server.port}") as channel:
                health = AsyncHealthStub(channel)
                inference = health_pb2.HealthCheckRequest(service="inference")
                liveness = health_pb2.HealthCheckRequest(service="liveness")
                stream = health.Watch(inference)
                live_stream = health.Watch(liveness)
                try:
                    assert (
                        await asyncio.wait_for(stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.SERVING
                    assert (
                        await asyncio.wait_for(live_stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.SERVING
                    engine["healthy"] = False
                    assert (
                        await asyncio.wait_for(stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                    assert (
                        await health.Check(liveness, timeout=5)
                    ).status == health_pb2.HealthCheckResponse.SERVING
                    engine["healthy"] = True
                    assert (
                        await asyncio.wait_for(stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.SERVING
                    setattr(
                        executor,
                        fatal_field,
                        RuntimeError("engine failed") if fatal_field == "_fatal_error" else True,
                    )
                    assert (
                        await asyncio.wait_for(stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                    assert (
                        await asyncio.wait_for(live_stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                    setattr(executor, fatal_field, None if fatal_field == "_fatal_error" else False)
                    await asyncio.sleep(0.05)
                    assert (
                        await health.Check(inference, timeout=5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                    assert (
                        await health.Check(liveness, timeout=5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                finally:
                    stream.cancel()
                    live_stream.cancel()
        finally:
            await server.stop(grace=0)

    asyncio.run(exercise_server())


def test_dead_engine_reported_by_llm_engine_dead_fails_liveness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead engine reported only through BaseLLM.engine_dead fails inference and liveness.

    The LLM and the executor proxy are the real classes: the server polls the
    real check_health() chain and reads the proxy's worker-death flag through
    BaseLLM.engine_dead, with no fatal error recorded.
    """
    from queue import Queue

    import tensorrt_llm.grpc.openengine.server as oe_server
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
    from tensorrt_llm.llmapi.llm import LLM

    monkeypatch.setattr(oe_server, "_HEALTH_CHECK_INTERVAL_SECONDS", 0.01)
    # The proxy fields check_health(), engine_dead and shutdown() read, with no workers.
    proxy = object.__new__(GenerationExecutorProxy)
    proxy.workers_started = False
    proxy._request_sender = None
    proxy.doing_shutdown = False
    proxy._error_queue = Queue()
    proxy._worker_process_monitor = SimpleNamespace(find_dead_worker=lambda: None)
    proxy._fatal_error = None
    proxy._engine_dead = False
    # The LLM fields BaseLLM.__init__ sets that the server reads.
    llm = object.__new__(LLM)
    llm.args = SimpleNamespace(guided_decoding_backend=None)
    llm._llm_id = "test-instance"
    llm._tokenizer = None
    llm._encode_only = False
    llm._executor = proxy

    async def exercise_server() -> None:
        server = OpenEngineServer("127.0.0.1", 0, llm, "test-model")
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{server.port}") as channel:
                health = AsyncHealthStub(channel)
                inference = health_pb2.HealthCheckRequest(service="inference")
                live_stream = health.Watch(health_pb2.HealthCheckRequest(service="liveness"))
                try:
                    assert (
                        await health.Check(inference, timeout=5)
                    ).status == health_pb2.HealthCheckResponse.SERVING
                    assert (
                        await asyncio.wait_for(live_stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.SERVING
                    # A worker died: the sticky flag is set, no fatal error is recorded.
                    proxy._engine_dead = True
                    assert (
                        await asyncio.wait_for(live_stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                    assert (
                        await health.Check(inference, timeout=5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                finally:
                    live_stream.cancel()
        finally:
            await server.stop(grace=0)

    asyncio.run(exercise_server())


def test_inference_health_recovers_after_monitor_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed poll clears readiness and a later successful poll restores it."""
    import tensorrt_llm.grpc.openengine.server as oe_server

    monkeypatch.setattr(oe_server, "_HEALTH_CHECK_INTERVAL_SECONDS", 0.01)
    engine = {"raise": False}

    def check_health() -> bool:
        if engine["raise"]:
            raise TypeError("health predicate failed")
        return True

    llm = SimpleNamespace(
        engine_dead=False,
        args=SimpleNamespace(guided_decoding_backend=None),
        llm_id="test-instance",
        tokenizer=None,
        check_health=check_health,
    )

    async def exercise_server() -> None:
        server = OpenEngineServer("127.0.0.1", 0, llm, "test-model")
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{server.port}") as channel:
                health = AsyncHealthStub(channel)
                inference = health_pb2.HealthCheckRequest(service="inference")
                liveness = health_pb2.HealthCheckRequest(service="liveness")
                assert (
                    await health.Check(inference, timeout=5)
                ).status == health_pb2.HealthCheckResponse.SERVING

                stream = health.Watch(inference)
                try:
                    assert (
                        await asyncio.wait_for(stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.SERVING
                    engine["raise"] = True
                    assert (
                        await asyncio.wait_for(stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                    assert (
                        await health.Check(inference, timeout=5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                    assert (
                        await health.Check(health_pb2.HealthCheckRequest(), timeout=5)
                    ).status == health_pb2.HealthCheckResponse.NOT_SERVING
                    assert (
                        await health.Check(liveness, timeout=5)
                    ).status == health_pb2.HealthCheckResponse.SERVING
                    engine["raise"] = False
                    assert (
                        await asyncio.wait_for(stream.read(), 5)
                    ).status == health_pb2.HealthCheckResponse.SERVING
                finally:
                    stream.cancel()
        finally:
            await server.stop(grace=0)

    asyncio.run(exercise_server())


@pytest.mark.parametrize("publisher_enabled", [False, True])
def test_event_startup_requires_loaded_publisher(publisher_enabled: bool) -> None:
    """Configured events must not advertise a source absent from the loaded engine."""
    from tensorrt_llm.grpc.openengine.kv_events import KvEventsUnavailableError

    llm = SimpleNamespace(
        engine_dead=False,
        args=SimpleNamespace(
            guided_decoding_backend=None,
            kv_cache_config=SimpleNamespace(
                kv_events_config=SimpleNamespace(enable_kv_cache_events=True, publisher="zmq")
            ),
        ),
        _executor=SimpleNamespace(
            get_kv_cache_capacity=lambda: {"kvEventsEnabled": True} if publisher_enabled else {},
            is_shutdown=lambda: False,
        ),
    )

    async def exercise_server() -> None:
        server = OpenEngineServer(host="127.0.0.1", port=0, llm=llm, model="test-model")
        try:
            if publisher_enabled:
                await server.start()
            else:
                with pytest.raises(KvEventsUnavailableError, match="no streaming publisher"):
                    await server.start()
        finally:
            await server.stop(grace=0)

    asyncio.run(exercise_server())


def test_is_loopback_classifies_bind_hosts() -> None:
    """The listener is unauthenticated, so a non-loopback bind must be flagged."""
    from tensorrt_llm.grpc.openengine.server import _is_loopback

    assert _is_loopback("127.0.0.1")
    assert _is_loopback("::1")
    assert _is_loopback("[::1]")
    assert _is_loopback("localhost")
    assert not _is_loopback("0.0.0.0")
    assert not _is_loopback("10.0.0.7")
    # An unresolvable name is not assumed safe.
    assert not _is_loopback("some-host")


class _StopLaunch(Exception):
    """Ends launch_server once the server would start accepting requests."""


@pytest.mark.parametrize(
    "request_stats,iteration_stats,output_dir,enabled",
    [
        (False, False, None, False),
        (True, False, None, True),
        (False, True, None, False),
        (True, True, None, True),
        ("false", False, None, False),
        ("0", False, None, False),
        ("off", True, None, False),
        (False, False, "/unused/perf-metrics", True),
    ],
)
@pytest.mark.parametrize("metrics_options", [{}, {"metrics_port": 0}])
def test_metrics_listener_preserves_engine_collection_config(
    monkeypatch: pytest.MonkeyPatch,
    request_stats: bool | str,
    iteration_stats: bool,
    output_dir: str | None,
    enabled: bool,
    metrics_options: dict,
) -> None:
    """Schema coercion and file-output opt-in must match HTTP; ports never enable export."""
    created = []
    import tensorrt_llm.grpc.openengine.server as oe_server

    class Model:
        def __init__(self, **kwargs) -> None:
            assert kwargs["return_perf_metrics"] == (
                True if output_dir is not None else request_stats
            )
            assert kwargs["enable_iter_perf_stats"] is iteration_stats
            self.llm_id = "test-instance"

        def shutdown(self) -> None:
            pass

    class Metrics:
        def __init__(self, llm, model, host, port, **kwargs) -> None:
            created.append((host, port))

        async def wait_for_collection(self) -> None:
            pass

    class Server:
        def __init__(self, **kwargs) -> None:
            pass

        def _needs_encoder_ipc_collection(self) -> bool:
            return False

        async def start(self) -> None:
            raise _StopLaunch

        async def stop(self) -> None:
            pass

    monkeypatch.setattr(oe_server, "PyTorchLLM", Model)
    monkeypatch.setattr(oe_server, "OpenEngineMetrics", Metrics)
    monkeypatch.setattr(oe_server, "OpenEngineServer", Server)
    with pytest.raises(_StopLaunch):
        oe_server.launch_server(
            "127.0.0.1",
            0,
            {
                "model": "test-model",
                "backend": "pytorch",
                "return_perf_metrics": request_stats,
                "enable_iter_perf_stats": iteration_stats,
                "perf_metrics_output_dir": output_dir,
            },
            **metrics_options,
        )
    assert created == (
        [("127.0.0.1", metrics_options.get("metrics_port", 8001))] if enabled else []
    )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--openengine-metrics-port", "8001"], "requires --grpc --grpc-protocol openengine"),
        (
            ["--grpc", "--openengine-metrics-port", "8001"],
            "requires --grpc --grpc-protocol openengine",
        ),
        (["--openengine-metrics-host", "0.0.0.0"], "requires --grpc --grpc-protocol openengine"),
        (
            [
                "--grpc",
                "--grpc-protocol",
                "openengine",
                "--port",
                "8001",
                "--openengine-metrics-port",
                "8001",
            ],
            "must differ from --port",
        ),
    ],
)
def test_metrics_cli_rejects_incompatible_server_options(
    arguments: list[str], message: str
) -> None:
    """Reject invalid metrics deployment combinations before attempting model load."""
    from click.testing import CliRunner

    from tensorrt_llm.commands.serve import serve

    result = CliRunner().invoke(serve, ["nonexistent-model", *arguments])
    assert result.exit_code == 2
    assert message in result.output


@pytest.mark.parametrize(
    ("endpoint", "override", "accepted"),
    [
        ("127.0.0.1:50051", None, True),
        ("127.0.0.1:50051", "127.0.0.1:50051", True),
        ("127.0.0.1:50051", "127.0.0.1:50052", False),
        (None, "127.0.0.1:50051", False),
    ],
    ids=["endpoint-only", "matching-override", "conflicting-override", "override-only"],
)
def test_cli_dispatches_remote_engine_to_openengine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    endpoint: str | None,
    override: str | None,
    accepted: bool,
) -> None:
    from click.testing import CliRunner

    import tensorrt_llm.commands.serve as serve_mod
    import tensorrt_llm.grpc.openengine.server as oe_server

    launch_endpoints: list[str | None] = []
    launch_server = Mock(
        side_effect=lambda **_: launch_endpoints.append(os.getenv("TLLM_ENGINE_ENDPOINT"))
    )
    provision = Mock(wraps=serve_mod._provision_kv_cache_pool)
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.setattr(serve_mod, "get_is_diffusion_only_model", lambda _model: False)
    monkeypatch.setattr(serve_mod, "_provision_kv_cache_pool", provision)
    monkeypatch.setattr(oe_server, "launch_server", launch_server)
    args = [str(tmp_path), "--grpc", "--grpc-protocol", "openengine"]
    if override is not None:
        config = tmp_path / "openengine.yaml"
        config.write_text(
            f"num_serve_frontends: '1'\nenv_overrides:\n  TLLM_ENGINE_ENDPOINT: '{override}'\n",
            encoding="utf-8",
        )
        args.extend(["--config", str(config)])
        args.extend(["--set", "kv_cache_config.kv_events_config.enable_kv_cache_events='false'"])
    result = CliRunner().invoke(
        serve_mod.serve,
        args,
        env={"TLLM_ENGINE_ENDPOINT": endpoint},
    )
    if not accepted:
        assert result.exit_code == 2, result.exception or result.output
        assert "does not allow env_overrides to change it" in result.output
        provision.assert_not_called()
        launch_server.assert_not_called()
        return
    assert result.exit_code == 0, result.exception or result.output
    assert launch_endpoints == [endpoint]
    llm_args = launch_server.call_args.kwargs["llm_args"]
    provision.assert_called_once()
    assert provision.call_args.kwargs["owns_engine"] is False
    assert llm_args["num_serve_frontends"] == 1


@pytest.mark.parametrize(
    ("value", "gc_enabled"),
    [("1", False), ("0", True), (None, True)],
)
def test_launch_server_disables_gc_only_when_requested(
    monkeypatch: pytest.MonkeyPatch, value: str | None, gc_enabled: bool
) -> None:
    """TRTLLM_SERVER_DISABLE_GC=1 turns cyclic GC off before serving, as trtllm-serve does."""
    import tensorrt_llm.grpc.openengine.server as oe_server

    if value is None:
        monkeypatch.delenv("TRTLLM_SERVER_DISABLE_GC", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_SERVER_DISABLE_GC", value)
    seen = {}

    class _Llm:
        def __init__(self, **kwargs) -> None:
            seen["engine_id"] = kwargs["_openengine_discovery"]["engine_id"]
            self.llm_id = "test-instance"

        def shutdown(self) -> None:
            pass

    class _Server:
        def __init__(self, **kwargs) -> None:
            seen["instance_id"] = kwargs["instance_id"]

        def _needs_encoder_ipc_collection(self) -> bool:
            return False

        async def start(self) -> None:
            seen["gc_enabled"] = gc.isenabled()
            raise _StopLaunch

        async def stop(self) -> None:
            pass

    monkeypatch.setattr(oe_server, "PyTorchLLM", _Llm)
    monkeypatch.setattr(oe_server, "OpenEngineServer", _Server)
    gc_was_enabled = gc.isenabled()
    gc.enable()
    try:
        with pytest.raises(_StopLaunch):
            oe_server.launch_server("127.0.0.1", 0, {"backend": "pytorch", "model": "test-model"})
    finally:
        if gc_was_enabled:
            gc.enable()
        else:
            gc.disable()

    assert seen["gc_enabled"] is gc_enabled
    assert seen["instance_id"] == seen["engine_id"]


@pytest.mark.parametrize(
    ("role", "nixl", "device", "failed", "expected"),
    [
        ("consume", True, "cuda:0", False, True),
        ("encode", True, "cuda:0", False, False),
        ("", True, "cuda:0", False, False),
        ("consume", False, "cuda:0", False, False),
        ("consume", True, "cpu", False, False),
        ("consume", True, "cuda:0", True, False),
    ],
)
def test_encoder_ipc_collection_is_scoped_to_healthy_cuda_nixl_consumers(
    role: str, nixl: bool, device: str, failed: bool, expected: bool
) -> None:
    import torch

    from tensorrt_llm.grpc.openengine.encoder_nixl import NixlEncoderCache

    if nixl:
        cache = object.__new__(NixlEncoderCache)
        cache.device = torch.device(device)
        cache.failed = failed
    else:
        cache = SimpleNamespace()
    server = object.__new__(OpenEngineServer)
    server._inference = SimpleNamespace(encoder_role=role, _encoder_cache=cache)

    assert server._needs_encoder_ipc_collection() is expected


def _launch_encoder_cleanup_case(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
    *,
    eligible: bool = True,
    initialized: bool = True,
    shutdown_error: RuntimeError | None = None,
    collect_error: RuntimeError | None = None,
    stop_error: RuntimeError | None = None,
    terminal_failure: bool = False,
    failed_during_stop: bool = False,
) -> None:
    import tensorrt_llm.grpc.openengine.server as oe_server

    handlers = {}
    main_thread = threading.get_ident()

    def signal(sig: int, handler) -> int:
        if callable(handler):
            handlers[sig] = handler
        else:
            events.append("signal_restore")
        return 0

    class Model:
        def __init__(self, **kwargs) -> None:
            self.llm_id = "test-instance"
            self.engine_dead = False
            self._executor = SimpleNamespace(_fatal_error=None, _engine_dead=False)

        def check_health(self) -> bool:
            return True

        def shutdown(self) -> None:
            events.append("native_shutdown")
            if shutdown_error is not None:
                raise shutdown_error
            self._executor = None

    class Server:
        def __init__(self, llm, **kwargs) -> None:
            self.llm = llm
            self.stopped = False

        def _needs_encoder_ipc_collection(self) -> bool:
            events.append("eligibility_after_shutdown" if self.stopped else "eligibility")
            return eligible and not (self.stopped and failed_during_stop)

        async def start(self) -> None:
            events.append("server_start")
            if terminal_failure:
                self.llm.engine_dead = True
                await asyncio.sleep(0)
            else:
                handlers[oe_server.signal.SIGTERM](oe_server.signal.SIGTERM, None)

        async def stop(self) -> None:
            self.stopped = True
            events.append("server_stop")
            if stop_error is not None:
                raise stop_error

    class Metrics:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def check_health(self) -> None:
            pass

        async def wait_for_collection(self) -> None:
            events.append("metrics_wait")

    class MetricsDirectory:
        def __init__(self, *args) -> None:
            pass

        def close(self) -> None:
            events.append("temp_close")

    def is_initialized() -> bool:
        events.append("initialized")
        return initialized

    def collect() -> None:
        assert threading.get_ident() != main_thread
        events.append("collect")
        if collect_error is not None:
            raise collect_error

    def is_available() -> bool:
        raise AssertionError("shutdown must not initialize or probe CUDA")

    monkeypatch.delenv("TRTLLM_SERVER_DISABLE_GC", raising=False)
    monkeypatch.setattr(oe_server, "PyTorchLLM", Model)
    monkeypatch.setattr(oe_server, "OpenEngineServer", Server)
    monkeypatch.setattr(oe_server, "OpenEngineMetrics", Metrics)
    monkeypatch.setattr(oe_server, "MetricsDirectory", MetricsDirectory)
    monkeypatch.setattr(oe_server.signal, "signal", signal)
    monkeypatch.setattr(oe_server.torch.cuda, "is_initialized", is_initialized)
    monkeypatch.setattr(oe_server.torch.cuda, "is_available", is_available)
    monkeypatch.setattr(oe_server.torch.cuda, "ipc_collect", collect)
    monkeypatch.setattr(oe_server.torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(oe_server.gc, "collect", lambda: events.append("forced_gc"))
    oe_server.launch_server(
        "127.0.0.1",
        0,
        {"backend": "pytorch", "model": "test-model", "return_perf_metrics": True},
    )


@pytest.mark.parametrize(
    ("eligible", "initialized", "collects"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_encoder_ipc_collection_follows_native_shutdown_before_final_cleanup(
    monkeypatch: pytest.MonkeyPatch, eligible: bool, initialized: bool, collects: bool
) -> None:
    events = []
    _launch_encoder_cleanup_case(monkeypatch, events, eligible=eligible, initialized=initialized)

    assert events[:4] == ["server_start", "eligibility", "server_stop", "native_shutdown"]
    assert events[-4:] == ["metrics_wait", "temp_close", "signal_restore", "signal_restore"]
    assert events.count("collect") == int(collects)
    if collects:
        assert (
            events.index("native_shutdown") < events.index("collect") < events.index("metrics_wait")
        )
    assert "forced_gc" not in events and "empty_cache" not in events


@pytest.mark.parametrize("failure", ["native", "collect", "stop"])
def test_encoder_ipc_cleanup_errors_preserve_native_and_final_cleanup(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    events = []
    message = {"native": "native failed", "collect": "collect failed", "stop": "stop failed"}[
        failure
    ]
    with pytest.raises(RuntimeError, match=message):
        _launch_encoder_cleanup_case(
            monkeypatch,
            events,
            shutdown_error=RuntimeError("native failed") if failure == "native" else None,
            collect_error=RuntimeError("collect failed"),
            stop_error=RuntimeError("stop failed") if failure == "stop" else None,
        )
    assert events[-4:] == ["metrics_wait", "temp_close", "signal_restore", "signal_restore"]
    assert events.count("collect") == int(failure != "native")


def test_encoder_ipc_cleanup_does_not_replace_recorded_terminal_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    with pytest.raises(RuntimeError, match="OpenEngine terminal engine failure"):
        _launch_encoder_cleanup_case(
            monkeypatch, events, terminal_failure=True, collect_error=RuntimeError("collect failed")
        )
    assert events.count("collect") == 1
    assert events[-4:] == ["metrics_wait", "temp_close", "signal_restore", "signal_restore"]


def test_encoder_ipc_collection_skips_transport_poisoned_during_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    _launch_encoder_cleanup_case(monkeypatch, events, failed_during_stop=True)
    assert events.index("eligibility") < events.index("server_stop")
    assert events.index("native_shutdown") < events.index("eligibility_after_shutdown")
    assert "initialized" not in events and "collect" not in events
    assert events[-4:] == ["metrics_wait", "temp_close", "signal_restore", "signal_restore"]


def test_cli_passes_media_defaults_to_openengine(monkeypatch, tmp_path):
    from click.testing import CliRunner

    import tensorrt_llm.commands.serve as serve_mod
    import tensorrt_llm.grpc.openengine.server as oe_server

    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)
    monkeypatch.setattr(serve_mod, "get_is_diffusion_only_model", lambda _model: False)
    monkeypatch.setattr(oe_server, "PyTorchLLM", Mock())
    server = Mock(side_effect=_StopLaunch)
    monkeypatch.setattr(oe_server, "OpenEngineServer", server)
    result = CliRunner().invoke(
        serve_mod.serve,
        [
            str(tmp_path),
            "--grpc",
            "--grpc-protocol",
            "openengine",
            "--gpus_per_node",
            "1",
            "--port",
            "0",
            "--media_io_kwargs",
            '{"video":{"num_frames":6}}',
        ],
    )
    assert isinstance(result.exception, _StopLaunch), result.output or result.exception
    assert server.call_args.kwargs["media_io_kwargs"] == {"video": {"num_frames": 6}}


@pytest.mark.parametrize("with_options", [False, True])
def test_cli_warns_once_for_unused_smg_media_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, with_options: bool
) -> None:
    from click.testing import CliRunner

    import tensorrt_llm.commands.serve as serve_mod

    pytest.importorskip("smg_grpc_proto")
    import tensorrt_llm.grpc.smg.server as smg_server

    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)
    monkeypatch.setattr(serve_mod, "get_is_diffusion_only_model", lambda _model: False)
    monkeypatch.setattr(smg_server, "launch_smg_server", Mock(side_effect=_StopLaunch))
    warning = Mock()
    monkeypatch.setattr(serve_mod.logger, "warning", warning)
    args = [str(tmp_path), "--grpc", "--gpus_per_node", "1", "--port", "0"]
    if with_options:
        args.extend(["--media_io_kwargs", '{"video":{"num_frames":6}}'])
    result = CliRunner().invoke(serve_mod.serve, args)
    assert isinstance(result.exception, _StopLaunch), result.output or result.exception
    messages = [
        call.args[0] for call in warning.call_args_list if "--media_io_kwargs" in call.args[0]
    ]
    assert len(messages) == int(with_options)
    if with_options:
        assert "--grpc-protocol smg" in messages[0] and "has no effect" in messages[0]

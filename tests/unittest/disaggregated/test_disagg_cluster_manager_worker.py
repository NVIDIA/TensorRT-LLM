# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import secrets
import subprocess
import sys
import tempfile
import time
from unittest.mock import ANY, AsyncMock, patch

import pytest
import pytest_asyncio
from test_cluster_storage import http_server_storage
from test_common.disagg_faults import Fault, FaultScenario

from tensorrt_llm.llmapi.disagg_utils import (DisaggClusterConfig,
                                              MinimalInstances, ServerRole)
from tensorrt_llm.serve.cluster_storage import (WatchEventType,
                                                create_cluster_storage,
                                                create_cluster_storage_client,
                                                key_time)
from tensorrt_llm.serve.coordinator_auth import CoordinatorAuthError
from tensorrt_llm.serve.disagg_auto_scaling import (DisaggClusterManager,
                                                    DisaggClusterWorker)

pytestmark = pytest.mark.cpu_only

INACTIVE_TIMEOUT = 4
HEARTBEAT_INTERVAL = 2

storage_types = ["http", "etcd", "etcd-signed"]


def worker_config(cluster_uri="http://localhost:18000", record_auth_key=None):
    return DisaggClusterConfig(cluster_uri=cluster_uri,
                               cluster_name="test",
                               minimal_instances=MinimalInstances(
                                   context_servers=1, generation_servers=1),
                               inactive_timeout_sec=INACTIVE_TIMEOUT,
                               heartbeat_interval_sec=HEARTBEAT_INTERVAL,
                               record_auth_key=record_auth_key)


@pytest.mark.asyncio
async def test_registration_failure_without_retry_returns_false():
    config = worker_config()
    storage = AsyncMock()
    storage.set.return_value = False
    worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001, config,
                                 storage)

    registered = await worker.register_worker(retry_interval=0)

    assert not registered
    assert worker._last_heartbeat == 0
    assert worker._heartbeat_task is None


@pytest.mark.asyncio
@pytest.mark.parametrize("starts", [False, True],
                         ids=["startup", "registration"])
async def test_a_server_that_fails_to_start_or_register_raises(
        tmp_path, monkeypatch, starts):
    """A server that could not start or register exits with an error."""
    from test_common.serve.app_factory import AggConfig, isolated_serve_env

    from tensorrt_llm.serve._base import app_builder

    class _Uvicorn:
        started = False
        should_exit = False

        async def serve(self, sockets=None):
            # Before uvicorn 0.50, serve() returns after a failed startup.
            self.started = starts
            while starts and not self.should_exit:
                await asyncio.sleep(0.01)

    monkeypatch.setattr(app_builder, "create_uvicorn_server",
                        lambda config: _Uvicorn())
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(role=ServerRole.CONTEXT))
        storage = AsyncMock()
        storage.set.side_effect = CoordinatorAuthError("refused")
        worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001,
                                     worker_config(), storage)
        server.disagg_cluster_worker = worker
        if starts:
            # The server raises the error that ended its registration.
            raised = pytest.raises(CoordinatorAuthError, match="refused")
        else:
            raised = pytest.raises(RuntimeError, match="failed to start")
        with raised:
            await asyncio.wait_for(server("127.0.0.1", 0), 10)
        # The registration task ended with the server.
        for task in asyncio.all_tasks():
            assert "_register_after_serving" not in repr(task.get_coro())


@pytest.mark.asyncio
async def test_deregister_during_retry_sleep_stops_registration():
    """Deregistering while register_worker is sleeping between retries ends the loop."""
    config = worker_config()
    storage = AsyncMock()
    first_refusal = asyncio.Event()

    async def refuse_once(*args, **kwargs):
        first_refusal.set()
        return False

    storage.set.side_effect = refuse_once
    storage.delete.return_value = True
    worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001, config,
                                 storage)

    reg_task = asyncio.create_task(worker.register_worker(retry_interval=0.05))
    await asyncio.wait_for(first_refusal.wait(), 5)
    await worker.deregister_worker()
    assert await asyncio.wait_for(reg_task, 5) is False
    assert storage.set.await_count == 1
    assert worker._heartbeat_task is None


@pytest.mark.asyncio
async def test_deregister_before_successful_set_returns_does_not_start_heartbeat(
):
    """Deregistering while an in-flight set() is about to succeed leaves worker deregistered."""
    config = worker_config()
    storage = AsyncMock()
    set_entered = asyncio.Event()
    allow_return = asyncio.Event()

    async def slow_set(*args, **kwargs):
        set_entered.set()
        await allow_return.wait()
        return True

    storage.set.side_effect = slow_set
    storage.delete.return_value = True
    worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001, config,
                                 storage)

    reg_task = asyncio.create_task(worker.register_worker(retry_interval=0.05))
    await asyncio.wait_for(set_entered.wait(), 5)
    await worker.deregister_worker()
    allow_return.set()
    assert await asyncio.wait_for(reg_task, 5) is False
    assert storage.set.await_count == 1
    assert worker._heartbeat_task is None


@pytest.mark.asyncio
async def test_registration_retries_past_the_recursion_limit():
    config = worker_config()
    storage = AsyncMock()
    refusals = sys.getrecursionlimit() + 100
    storage.set.side_effect = [False] * refusals + [True]
    worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001, config,
                                 storage)
    try:
        assert await worker.register_worker(retry_interval=1e-6)
    finally:
        await worker.deregister_worker()

    assert storage.set.await_count == refusals + 1


@pytest.mark.asyncio
async def test_heartbeat_recovery_overwrites_stale_registration():
    config = worker_config()
    storage = AsyncMock()
    storage.expire.return_value = False
    worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001, config,
                                 storage)
    worker._last_heartbeat = 0
    worker._registration_expires_at = key_time() + config.inactive_timeout_sec
    worker._heartbeat_task = asyncio.current_task()

    async def stop_after_registration(*args, **kwargs):
        worker._stop = True
        return True

    storage.set.side_effect = stop_after_registration

    await asyncio.wait_for(worker._heartbeat(),
                           timeout=config.inactive_timeout_sec * 2)

    # Retrying is only worth it when the refresh stalled; "not refreshed" is a
    # final answer, so burning the TTL window on it would only delay recovery.
    assert storage.expire.await_count == 1, (
        "a definitive refusal must not be retried inside the TTL window")
    storage.set.assert_awaited_once_with(worker.worker_key,
                                         ANY,
                                         overwrite_if_exists=True,
                                         ttl=config.inactive_timeout_sec)


@pytest.mark.asyncio
async def test_a_refused_signature_after_startup_stops_neither_heartbeat_nor_shutdown(
):
    config = worker_config()
    storage = AsyncMock()
    worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001, config,
                                 storage)
    worker._last_heartbeat = 0
    worker._registration_expires_at = key_time() + config.inactive_timeout_sec
    refused = CoordinatorAuthError("refused")

    async def refuse_once(*args, **kwargs):
        if storage.expire.await_count == 1:
            raise refused
        worker._stop = True
        return True

    storage.expire.side_effect = refuse_once
    # The heartbeat beats again after the refusal.
    await asyncio.wait_for(worker._heartbeat(),
                           timeout=config.inactive_timeout_sec * 2)
    assert storage.expire.await_count == 2
    # Deregistering reports the refusal instead of raising it into the shutdown.
    storage.delete.side_effect = refused
    assert not await worker.deregister_worker()


@pytest.mark.asyncio
async def test_heartbeat_survives_stalled_refresh_within_ttl():
    """A stalled refresh RPC must not let a live worker's registration lapse.

    The storage client bounds a request only by its own coarse timeout, which
    can exceed the whole TTL. If the heartbeat spends the window on a single
    attempt, the coordinator evicts a healthy worker mid-request, so the
    refresh must retry inside the window instead.
    """
    config = worker_config()
    storage = AsyncMock()
    worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001, config,
                                 storage)

    refreshed_at = []
    scenario = FaultScenario([
        Fault("storage.expire",
              worker.worker_key,
              "delay",
              gate="stalled-refresh")
    ])

    async def refresh():
        refreshed_at.append(key_time())
        worker._stop = True
        return True

    async def stalled_then_ok(*args, **kwargs):
        return await scenario.run("storage.expire", worker.worker_key, refresh)

    storage.expire.side_effect = stalled_then_ok
    worker._last_heartbeat = key_time()
    worker._registration_expires_at = (key_time() + config.inactive_timeout_sec)
    deadline = worker._registration_expires_at
    worker._heartbeat_task = asyncio.current_task()

    await asyncio.wait_for(worker._heartbeat(),
                           timeout=config.inactive_timeout_sec * 4)

    assert storage.expire.await_count > 1, (
        "a stalled refresh must be retried, not awaited for the whole window")
    assert refreshed_at, "the refresh never succeeded"
    assert refreshed_at[0] < deadline, (
        f"refresh landed at {refreshed_at[0]} after the registration expired "
        f"at {deadline}")
    storage.set.assert_not_awaited()
    scenario.assert_consumed()
    scenario.assert_idle()
    events = [event.event for event in scenario.trace]
    assert events == ["entered", "blocked", "cancelled", "entered", "completed"]


@pytest.mark.asyncio
async def test_refresh_timeout_past_grace_returns_without_retry():
    config = worker_config()
    storage = AsyncMock()
    storage.expire.side_effect = asyncio.TimeoutError
    worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001, config,
                                 storage)
    worker._registration_expires_at = 100

    with patch("tensorrt_llm.serve.disagg_auto_scaling.key_time",
               side_effect=[105, 105]):
        assert not await worker._refresh_registration()

    assert storage.expire.await_count == 1


def get_uri(storage_type):
    if storage_type == "http":
        return "http://localhost:18000"
    elif storage_type in ("etcd", "etcd-signed"):
        return "etcd://localhost:2379"
    else:
        raise ValueError(f"Invalid storage type: {storage_type}")


@pytest.fixture(scope="module")
def config(request):
    record_auth_key = (secrets.token_hex(16)
                       if request.param == "etcd-signed" else None)
    return worker_config(get_uri(request.param), record_auth_key)


@pytest.fixture(scope="module")
def storage_server(config):
    if config.cluster_uri.startswith("http"):
        port = 18000
        server, cluster_storage = http_server_storage(port)
        with server.run_in_thread():
            yield cluster_storage, config.cluster_uri
    elif config.cluster_uri.startswith("etcd"):
        with tempfile.TemporaryDirectory() as temp_dir:
            etcd = subprocess.Popen(
                ["etcd", "--data-dir", temp_dir, "--log-level", "debug"])
            time.sleep(2)  # wait for etcd to start
            yield create_cluster_storage(
                config.cluster_uri, config.cluster_name,
                **config.cluster_storage_options()), config.cluster_uri
        etcd.kill()
        etcd.wait()
    else:
        raise ValueError(f"Invalid cluster storage URI: {config.cluster_uri}")


@pytest_asyncio.fixture(scope="function")
async def storage_client(config, storage_server):
    _, cluster_uri = storage_server
    return create_cluster_storage_client(cluster_uri, "test",
                                         **config.cluster_storage_options())


@pytest_asyncio.fixture(scope="function")
async def cluster_manager(config, storage_server):
    storage, cluster_uri = storage_server
    manager = DisaggClusterManager(config, storage)
    await manager.start()
    yield manager
    await manager.stop()


@pytest.mark.parametrize("config", storage_types, indirect=True)
@pytest.mark.threadleak(
    enabled=False
)  # ignore thread leak for python-etcd3 watch thread, there is no way to stop it
@pytest.mark.asyncio(scope="module")
async def test_init_workers_first(config, storage_server):
    try:
        # init workers before initializing the manager, so the manager should be able to
        # get the pre-registered workers
        server, storage_uri = storage_server
        storage_client = create_cluster_storage_client(
            storage_uri, "test", **config.cluster_storage_options())
        ctx_worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001,
                                         config, storage_client)
        gen_worker = DisaggClusterWorker(ServerRole.GENERATION, "127.0.0.1",
                                         8002, config, storage_client)
        await ctx_worker.register_worker()
        await gen_worker.register_worker()

        cluster_manager = DisaggClusterManager(config, server)
        await cluster_manager.start()
        existing_workers = await cluster_manager.watch_workers(
            get_existing_first=True)
        assert set([worker.worker_id for worker in existing_workers]) == {
            ctx_worker.worker_id,
            gen_worker.worker_id,
        }

        assert await cluster_manager.is_ready() == True
    finally:
        await ctx_worker.deregister_worker()
        await gen_worker.deregister_worker()


async def register_worker_and_watch(cluster_manager, storage_client, config):
    assert cluster_manager.current_ctx_worker_num == 0
    assert cluster_manager.current_gen_worker_num == 0
    await cluster_manager.watch_workers()
    try:
        await asyncio.wait_for(cluster_manager.get_worker_events(), timeout=1)
    except asyncio.TimeoutError:
        pass
    assert await cluster_manager.is_ready() == False

    ctx_worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001,
                                     config, storage_client)
    await cluster_manager.watch_workers()
    await ctx_worker.register_worker()
    worker_events = await cluster_manager.get_worker_events()
    assert worker_events == [(ctx_worker.worker_info, WatchEventType.SET)]
    assert cluster_manager.current_ctx_worker_num == 1
    assert cluster_manager.current_gen_worker_num == 0
    assert await cluster_manager.is_ready() == False

    gen_worker = DisaggClusterWorker(ServerRole.GENERATION, "127.0.0.1", 8002,
                                     config, storage_client)
    await gen_worker.register_worker()
    worker_events = await cluster_manager.get_worker_events()
    assert worker_events == [(gen_worker.worker_info, WatchEventType.SET)]
    assert cluster_manager.current_ctx_worker_num == 1
    assert cluster_manager.current_gen_worker_num == 1
    assert await cluster_manager.is_ready() == True
    return ctx_worker, gen_worker


@pytest.mark.parametrize("config", storage_types, indirect=True)
@pytest.mark.threadleak(enabled=False)
@pytest.mark.timeout(20)
@pytest.mark.asyncio(scope="module")
async def test_watch_workers(cluster_manager, storage_client, config):
    try:
        ctx_worker, gen_worker = await register_worker_and_watch(
            cluster_manager, storage_client, config)
    finally:
        await ctx_worker.deregister_worker()
        await gen_worker.deregister_worker()


@pytest.mark.parametrize("config", storage_types, indirect=True)
@pytest.mark.threadleak(enabled=False)
@pytest.mark.timeout(20)
@pytest.mark.asyncio(scope="module")
async def test_unwatch_workers(cluster_manager, storage_client, config):
    try:
        ctx_worker, gen_worker = await register_worker_and_watch(
            cluster_manager, storage_client, config)
        await cluster_manager.unwatch_workers()
        with pytest.raises(ValueError):
            await cluster_manager.get_worker_events()
    finally:
        await ctx_worker.deregister_worker()
        await gen_worker.deregister_worker()


@pytest.mark.parametrize("config", storage_types, indirect=True)
@pytest.mark.threadleak(enabled=False)
@pytest.mark.timeout(20)
@pytest.mark.asyncio(scope="module")
async def test_watch_register_then_deregister(cluster_manager, storage_client,
                                              config):
    try:
        ctx_worker, gen_worker = await register_worker_and_watch(
            cluster_manager, storage_client, config)

        await ctx_worker.deregister_worker()
        worker_events = await cluster_manager.get_worker_events()
        assert worker_events == [(ctx_worker.worker_info, WatchEventType.DELETE)
                                 ]
        assert cluster_manager.current_ctx_worker_num == 0
        assert cluster_manager.current_gen_worker_num == 1
        assert await cluster_manager.is_ready() == False

        await gen_worker.deregister_worker()
        worker_events = await cluster_manager.get_worker_events()
        assert worker_events == [(gen_worker.worker_info, WatchEventType.DELETE)
                                 ]
        assert cluster_manager.current_ctx_worker_num == 0
        assert cluster_manager.current_gen_worker_num == 0
        assert await cluster_manager.is_ready() == False
    finally:
        await ctx_worker.deregister_worker()
        await gen_worker.deregister_worker()


@pytest.mark.timeout(20)
@pytest.mark.parametrize("config", storage_types, indirect=True)
@pytest.mark.threadleak(enabled=False)
@pytest.mark.asyncio(scope="module")
async def test_cluster_worker_heartbeat(cluster_manager, storage_client,
                                        config):

    async def wait_for_worker_events(expected_new_event_num,
                                     expected_dead_event_num):
        new_worker_ids = []
        dead_workers_ids = []
        while len(new_worker_ids) < expected_new_event_num or len(
                dead_workers_ids) < expected_dead_event_num:
            try:
                worker_events = await asyncio.wait_for(
                    cluster_manager.get_worker_events(), timeout=2)
                new_workers = [
                    worker_info.worker_id
                    for worker_info, event_type in worker_events
                    if event_type == WatchEventType.SET
                ]
                dead_workers = [
                    worker_info.worker_id
                    for worker_info, event_type in worker_events
                    if event_type == WatchEventType.DELETE
                ]
                print(f"Worker events: {worker_events} {time.time()}")
                new_worker_ids += new_workers
                dead_workers_ids += dead_workers
            except asyncio.TimeoutError:
                pass
        return new_worker_ids, dead_workers_ids

    ctx_worker = None
    gen_worker = None
    try:
        await cluster_manager.start()
        await cluster_manager.watch_workers()
        ctx_worker = DisaggClusterWorker(ServerRole.CONTEXT, "127.0.0.1", 8001,
                                         config, storage_client)
        gen_worker = DisaggClusterWorker(ServerRole.GENERATION, "127.0.0.1",
                                         8002, config, storage_client)

        keep_heartbeat = True
        assert await ctx_worker.register_worker(validator=lambda: keep_heartbeat
                                                )
        assert await gen_worker.register_worker(validator=lambda: keep_heartbeat
                                                )
        worker_ids = set([ctx_worker.worker_id, gen_worker.worker_id])
        new_worker_ids, dead_workers_ids = await wait_for_worker_events(2, 0)
        assert set(new_worker_ids) == worker_ids
        assert len(dead_workers_ids) == 0
        assert await cluster_manager.is_ready() == True

        await asyncio.sleep(config.inactive_timeout_sec + 1)
        assert await cluster_manager.is_ready() == True

        # stop heartbeat, then we should see two workers deleted
        keep_heartbeat = False
        new_worker_ids, dead_workers_ids = await wait_for_worker_events(0, 2)
        assert len(new_worker_ids) == 0
        assert len(dead_workers_ids) == 2
        assert set(dead_workers_ids) == worker_ids
        assert await cluster_manager.is_ready() == False

        # resume heartbeat, both workers should detect expiry and re-register
        keep_heartbeat = True
        new_worker_ids, dead_workers_ids = await asyncio.wait_for(
            wait_for_worker_events(2, 0), timeout=2 * INACTIVE_TIMEOUT)
        assert set(new_worker_ids) == worker_ids
        assert len(dead_workers_ids) == 0
        assert await cluster_manager.is_ready() is True
    finally:
        if ctx_worker is not None:
            await ctx_worker.deregister_worker()
        if gen_worker is not None:
            await gen_worker.deregister_worker()


@pytest.mark.parametrize("config", ["etcd-signed"], indirect=True)
@pytest.mark.threadleak(enabled=False)
@pytest.mark.timeout(20)
@pytest.mark.asyncio(scope="module")
async def test_signed_cluster_ignores_workers_without_the_key(
        cluster_manager, storage_server, storage_client, config):
    _, cluster_uri = storage_server
    unsigned_worker = DisaggClusterWorker(
        ServerRole.CONTEXT, "127.0.0.1", 8003, config,
        create_cluster_storage_client(cluster_uri, "test"))
    signed_worker = DisaggClusterWorker(ServerRole.GENERATION, "127.0.0.1",
                                        8004, config, storage_client)
    try:
        await cluster_manager.watch_workers()
        assert await unsigned_worker.register_worker()
        await unsigned_worker.deregister_worker()
        assert await signed_worker.register_worker()
        # The unsigned worker's registration and removal are not reported.
        expected = [(signed_worker.worker_info, WatchEventType.SET)]
        assert await asyncio.wait_for(cluster_manager.get_worker_events(),
                                      timeout=5) == expected
        assert cluster_manager.current_ctx_worker_num == 0
    finally:
        await unsigned_worker.deregister_worker()
        await signed_worker.deregister_worker()

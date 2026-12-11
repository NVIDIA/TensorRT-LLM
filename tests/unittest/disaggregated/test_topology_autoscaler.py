# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgpack
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers
from tensorrt_llm.serve.switch_transaction import (
    ResourceGroup,
    SwitchPlan,
    SwitchTransactionCoordinator,
    mount_switch_routes,
)
from tensorrt_llm.serve.topology_autoscaler import (
    TopologyAutoscaler,
    TopologyLoadSnapshot,
    TopologyPolicyConfig,
)

pytestmark = pytest.mark.cpu_only

LATENCY = ("tep0", "tep1", "tep2", "tep3")
THROUGHPUT = ("dep",)


def policy() -> TopologyPolicyConfig:
    return TopologyPolicyConfig(
        latency_templates=LATENCY,
        throughput_templates=THROUGHPUT,
        latency_kv_capacity=100,
        throughput_kv_capacity=200,
        high_concurrency=100,
        itl_slo_s=0.02,
        ttft_slo_s=0.5,
        sustain_s=30,
        cooldown_s=180,
        max_sample_gap_s=10,
    )


def load(at: float, running: int, revision: int = 0, **overrides) -> TopologyLoadSnapshot:
    return TopologyLoadSnapshot(
        **{
            "revision": revision,
            "observed_at": at,
            "running_requests": running,
            "queued_requests": 0,
            "kv_utilization": 0.1,
            "p90_ttft_s": 0.2,
            "p90_itl_s": 0.01,
            "remaining_capacity": 150,
            "estimated_drain_s": 2,
            **overrides,
        }
    )


def test_replay_ramp_burst_hysteresis_and_cooldown() -> None:
    scaler = TopologyAutoscaler("g", policy())
    active, revision, committed_at = LATENCY, 0, 0
    switches = []
    # 10 second samples. The initial spike drops back inside the hysteresis
    # band; the later high plateau and the low plateau each persist.
    timeline = [120, 80, 100, 105, 130, 115] + [80] * 8 + [60] * 16
    for i, running in enumerate(timeline):
        at = i * 10
        plan = scaler.observe(
            load(at, running, revision),
            now=at,
            revision=revision,
            active=active,
            phase="COMMITTED" if revision else "IDLE",
            committed_at=committed_at,
        )
        if plan:
            assert plan.sources == active
            assert plan.expected_revision == revision
            active, revision, committed_at = plan.targets, revision + 1, at
            switches.append((at, plan.targets))

    assert switches == [(50, THROUGHPUT), (260, LATENCY)]


@pytest.mark.parametrize(
    "updates",
    [
        {"running_requests": 101},
        {"queued_requests": 1, "p90_ttft_s": 0.6},
        {"queued_requests": 1, "p90_itl_s": 0.03},
        {"kv_utilization": 0.85},
    ],
)
def test_replay_pressure_requires_a_contiguous_safe_window(updates: dict) -> None:
    scaler = TopologyAutoscaler("g", policy())

    def observe(at: float, **changes) -> SwitchPlan | None:
        current = {"running_requests": 70, **updates, **changes}
        running = current.pop("running_requests")
        return scaler.observe(
            load(at, running, **current),
            now=at,
            revision=0,
            active=LATENCY,
            phase="IDLE",
            committed_at=0,
        )

    for at in (0, 10, 20):
        assert observe(at) is None
    assert observe(30, remaining_capacity=10) is None
    for at in (40, 50, 60):
        assert observe(at) is None
    assert observe(70, estimated_drain_s=31) is None
    for at in (80, 100, 110, 120):
        assert observe(at) is None
    plan = observe(130)
    assert plan is not None and plan.targets == THROUGHPUT


def test_replay_rejects_stale_load_and_unpublished_revision() -> None:
    scaler = TopologyAutoscaler("g", policy())

    def observe(at: float, **changes) -> SwitchPlan | None:
        kwargs = dict(now=at, revision=2, active=THROUGHPUT, phase="COMMITTED", committed_at=0)
        return scaler.observe(load(at, 50, 2), **{**kwargs, **changes})

    for at in (0, 10, 20):
        assert observe(at) is None
    assert observe(30, revision=3) is None
    assert observe(40, revision=2) is None
    # A new revision cannot inherit even a completed sustain window.
    for at in (50, 60, 70, 80):
        snapshot = load(at, 50, 3)
        actual_time = 95 if at == 70 else at
        assert (
            scaler.observe(
                snapshot,
                now=actual_time,
                revision=3,
                active=THROUGHPUT,
                phase="COMMITTED",
                committed_at=0,
            )
            is None
        )
    for at in (90, 100, 110):
        assert (
            scaler.observe(
                load(at, 50, 3),
                now=at,
                revision=3,
                active=THROUGHPUT,
                phase="CHECK_CAPACITY",
                committed_at=0,
            )
            is None
        )
    for at in (120, 130, 140, 150):
        # This KV occupancy would nearly fill the smaller target.
        assert (
            scaler.observe(
                load(at, 50, 3, kv_utilization=0.45),
                now=at,
                revision=3,
                active=THROUGHPUT,
                phase="COMMITTED",
                committed_at=0,
            )
            is None
        )


def test_signed_observation_uses_manual_transaction_entrypoint(monkeypatch) -> None:
    # The actual coordinator route installs both manual and automatic handlers.
    tx = Mock(spec=SwitchTransactionCoordinator)
    tx.policy_config = {"g": policy().model_dump()}
    devices = Mock(spec=ResourceGroup)
    devices.devices.return_value = {"GPU-1"}
    tx.groups = {"g": devices}
    tx.terminal = SwitchTransactionCoordinator.terminal
    tx.status = AsyncMock(
        return_value={
            "revision": 0,
            "active": LATENCY,
            "phase": "IDLE",
            "committed_at": 0,
            "launch": None,
        }
    )
    tx.switch = AsyncMock(return_value={"phase": "CHECK_CAPACITY"})
    app = FastAPI()
    mount_switch_routes(app, tx, "control-key")
    path = "/topology/g/observe"
    with TestClient(app) as client:
        initial = int(time.time())
        assert client.post(path, json=load(initial, 120).model_dump()).status_code == 401
        for offset in (0, 10, 20, 30):
            at = initial + offset
            monkeypatch.setattr(time, "time", lambda: at)
            payload = load(at, 120).model_dump_json().encode()
            headers = build_runtime_control_auth_headers("control-key", "POST", path, payload)
            response = client.post(
                path,
                content=payload,
                headers={"Content-Type": "application/json", **headers},
            )
            assert response.status_code == 200
            assert response.json()["switch_requested"] == (offset == 30)
    tx.switch.assert_awaited_once()
    plan = tx.switch.await_args.args[0]
    assert plan == SwitchPlan(
        group="g",
        expected_revision=0,
        sources=LATENCY,
        targets=THROUGHPUT,
        operation_id=response.json()["operation_id"],
    )


@pytest.mark.parametrize("value", [float("nan"), -1, None])
def test_bad_measurement_cannot_trigger_a_switch(value: float | None) -> None:
    with pytest.raises(ValidationError):
        load(10, 100, estimated_drain_s=value)


def native_row(now, rank, *, running=0, queued=0, used=4):
    from datetime import datetime, timezone

    return {
        "iter": 42,
        "attentionDpRank": rank,
        "timestamp": datetime.fromtimestamp(now, timezone.utc).strftime("%m-%d-%Y %H:%M:%S.%f"),
        "inflightBatchingStats": {"numScheduledRequests": running, "numPausedRequests": 0},
        "numQueuedRequests": queued,
        "kvCacheStats": {"maxNumBlocks": 64, "usedNumBlocks": used},
    }


def test_native_worker_sample_requires_fresh_complete_dp_iteration():
    from tensorrt_llm.commands.topology_observer import WorkerLimits, worker_sample

    limits = WorkerLimits(dp_ranks=2, slots_per_rank=8, kv_blocks_per_request=4)
    with pytest.raises(ValueError, match="complete"):
        worker_sample([native_row(100, 0)], limits, 101, 10)
    with pytest.raises(ValueError, match="stale"):
        worker_sample([native_row(100, 0), native_row(100, 1)], limits, 120, 10)


def test_observer_reads_native_serving_metrics_and_signs_snapshot(tmp_path, monkeypatch):
    import asyncio

    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", "test-secret")
    asyncio.run(exercise_http_observer(tmp_path))


async def exercise_http_observer(tmp_path):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from tensorrt_llm.commands.standby_launch import load_topology
    from tensorrt_llm.commands.topology_observer import ObserverConfig, WorkerLimits, run
    from tensorrt_llm.serve.runtime_control_auth import (
        RuntimeControlReplayCache,
        validate_runtime_control_request,
    )
    from tensorrt_llm.serve.switch_transaction import ResourceGroup, Template

    now = time.time()

    async def source_metrics(request):
        return web.json_response(
            [native_row(now, 0, running=4, queued=1), native_row(now, 1, running=3)]
        )

    async def base_metrics(request):
        return web.json_response([native_row(now, 0, running=1, queued=2, used=40)])

    source, base, admin = web.Application(), web.Application(), web.Application()
    source.router.add_get("/metrics", source_metrics)
    base.router.add_get("/metrics", base_metrics)
    snapshots = []
    replay = RuntimeControlReplayCache()
    async with TestServer(source) as s, TestServer(base) as b:
        source_addr, base_addr = s.make_url("/").raw_authority, b.make_url("/").raw_authority

        async def handle(request):
            if request.path == "/api/v1/query":
                q = request.query["query"]
                assert 'job="stream"' in q and "timestamp(" in q
                value = "0.5" if "gen_first_token_latency" in q else "0.01"
                return web.json_response(
                    {"status": "success", "data": {"result": [{"value": [time.time(), value]}]}}
                )
            validate_runtime_control_request(
                "test-secret",
                request.method,
                request.path,
                await request.read(),
                request.headers,
                replay,
            )
            if request.path == "/switch/status/g":
                return web.json_response(
                    {"phase": "COMMITTED", "active": ["dep"], "revision": 4, "launch": None}
                )
            if request.path == "/cluster_info":
                return web.Response(
                    body=msgpack.packb(
                        {"is_ready": True, "server_lists": {"generation": [source_addr, base_addr]}}
                    ),
                    content_type="application/msgpack",
                )
            assert request.path == "/topology/g/observe"
            snapshots.append(TopologyLoadSnapshot.model_validate(await request.json()))
            return web.json_response({"switch_requested": False})

        admin.router.add_route("*", "/{path:.*}", handle)
        async with TestServer(admin) as a:
            costs = {"gpu": 16}
            template = Template(
                address=source_addr,
                role="generation",
                cold_bytes=costs,
                wake_bytes=costs,
                parked_tags=("model",),
            )
            group = ResourceGroup(
                templates={
                    "dep": template,
                    "alt": template.model_copy(update={"address": "unused:8001"}),
                },
                reserve_bytes=1,
                primary=("dep",),
            )
            limits = WorkerLimits(dp_ranks=2, slots_per_rank=8, kv_blocks_per_request=4)
            config = ObserverConfig(
                members={"dep": limits, "alt": limits},
                base={base_addr: limits.model_copy(update={"dp_ranks": 1})},
                max_output_tokens=32,
                frontend_job="stream",
            )
            url = str(a.make_url("/"))
            topology = tmp_path / "topology.yaml"
            config_path = tmp_path / "observer.json"
            rule = policy().model_copy(update={"latency_templates": ("alt",)})
            topology.write_text(
                yaml.safe_dump(
                    {
                        "groups": {"g": group.model_dump(mode="json")},
                        "policy": {"g": rule.model_dump(mode="json")},
                        "launch": {"g": {"dep": {"command": ["local-to-the-supervisor"]}}},
                    }
                )
            )
            config_path.write_text(config.model_dump_json())
            await run(
                SimpleNamespace(
                    topology=load_topology(str(topology), observer=True),
                    group="g",
                    config=config_path,
                    capacity_report=None,
                    coordinator=url,
                    prometheus=url,
                    interval=3,
                    once=True,
                )
            )

    (snapshot,) = snapshots
    assert snapshot.revision == 4
    assert (snapshot.running_requests, snapshot.queued_requests) == (7, 1)
    assert snapshot.remaining_capacity == 3
    assert snapshot.kv_utilization == 4 / 64
    assert snapshot.estimated_drain_s == pytest.approx(0.82)

# Copyright (c) 2026, NVIDIA CORPORATION.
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
"""End-to-end coordinator/worker disagg serving with mocked ctx/gen workers.

CPU-only, MPI-free, single-process (three uvicorn threads):

  * mocked ctx + gen HTTP workers serve ``/health`` + ``/v1/completions``
    (ctx returns a context_only response with disaggregated_params so the disagg
    server proceeds to gen; gen returns the final completion text),
  * a real ``CoordinatorServer`` (wrapping a ``DisaggCoordinatorService``) runs on
    an internal port -- the gen router is a *stateful* conversation router, so gen
    placement is delegated to it via ``/select``; the ctx router is round-robin
    (placed locally in the disagg server),
  * a real ``OpenAIDisaggServer`` in worker mode (``coordinator_url`` set, so it
    holds a ``CoordinatorClient``) serves the public ``/v1/completions``.

A real HTTP completion is sent to the disagg server and must round-trip
ctx -> (coordinator /select) -> gen, returning the gen worker's text. This
exercises the whole chain including the coordinator HTTP hop.
"""

import asyncio
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import aiohttp
import pytest
import uvicorn
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client.parser import text_string_to_metric_families

from tensorrt_llm.llmapi.disagg_utils import (
    CtxGenServerConfig,
    DisaggClusterConfig,
    DisaggServerConfig,
    RouterConfig,
    ServerRole,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.serve import openai_disagg_server
from tensorrt_llm.serve._base.msgspec_route import _MsgspecRequest
from tensorrt_llm.serve.coordinator_server import CoordinatorServer
from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService, make_coordinator_session
from tensorrt_llm.serve.openai_client import OpenAIHttpClient
from tensorrt_llm.serve.openai_disagg_server import OpenAIDisaggServer

GEN_TEXT = "HELLO_FROM_GEN"

# The uvicorn worker threads / CLI-output pump thread are background threads that
# outlive a strict thread snapshot; exempt this module (same as the other e2e).
pytestmark = [pytest.mark.threadleak(enabled=False), pytest.mark.cpu_only]


@pytest.fixture(autouse=True)
def _reset_prometheus_registry():
    """Reset role-prefixed Prometheus counters.

    Counters use the global default registry, so clear it between tests to avoid
    duplicate-timeseries errors when another server is built in this process.
    """
    from prometheus_client import REGISTRY

    yield
    for collector in list(REGISTRY._collector_to_names):
        try:
            REGISTRY.unregister(collector)
        except Exception:
            pass


def _free_port():
    import socket

    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _UvicornThread:
    """Run a FastAPI app in a background uvicorn server thread."""

    def __init__(self, app, port):
        self.port = port
        self._server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self):
        self._thread.start()
        for _ in range(100):
            if self._server.started:
                break
            time.sleep(0.1)
        return self

    def __exit__(self, *a):
        self._server.should_exit = True
        self._thread.join(timeout=10)


def _mock_worker_app(role: str) -> FastAPI:
    """A ctx or gen worker: /health + /server_info + /v1/completions."""
    app = FastAPI()

    @app.get("/health")
    async def health():
        return Response(status_code=200)

    @app.get("/server_info")
    async def server_info():
        return JSONResponse({"kv_cache_hash_algo": "v1"})

    @app.post("/v1/completions")
    async def completions(raw: Request):
        body = await _MsgspecRequest(raw.scope, raw.receive).json()
        dp = body.get("disaggregated_params") or {}
        model = body.get("model", "m")
        if dp.get("request_type") == "context_only":
            # Context phase: return disagg params so the disagg server proceeds
            # to the gen worker (finish_reason "length" => needs generation).
            rid = dp.get("disagg_request_id")
            return JSONResponse(
                {
                    "id": "cmpl-ctx",
                    "object": "text_completion",
                    "created": 0,
                    "model": model,
                    "prompt_token_ids": [1, 2, 3],
                    "choices": [
                        {
                            "index": 0,
                            "text": "",
                            "finish_reason": "length",
                            "disaggregated_params": {
                                "request_type": "context_only",
                                "ctx_request_id": rid,
                                "disagg_request_id": rid,
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3},
                }
            )
        # Generation phase: final answer.
        return JSONResponse(
            {
                "id": "cmpl-gen",
                "object": "text_completion",
                "created": 0,
                "model": model,
                "choices": [{"index": 0, "text": GEN_TEXT, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }
        )

    return app


class _ReadinessClient:
    """Minimal client the coordinator uses only for server readiness probing.

    In coordinator/worker mode the coordinator never sends completions (the disagg
    servers do), so its readiness client needs no metrics -- reusing the real
    ``check_ready_for_servers`` keeps the probe faithful while avoiding a second
    set of role-prefixed Prometheus counters in this single-process test.
    """

    def __init__(self, router):
        self._router = router
        self._session = aiohttp.ClientSession()

    async def check_ready(self):
        ready, unready = await OpenAIHttpClient.check_ready_for_servers(
            self._session, self._router.servers
        )
        if ready:
            await self._router.prepare_servers(ready)
        return ready, unready

    async def shutdown(self):
        await self._session.close()


def _make_config(ctx_url, gen_url, public_port):
    def host_port(url):
        return url.split(":")[0], int(url.split(":")[1])

    ctx_host, ctx_port = host_port(ctx_url)
    gen_host, gen_port = host_port(gen_url)
    return DisaggServerConfig(
        server_configs=[
            CtxGenServerConfig(type="ctx", hostname=ctx_host, port=ctx_port),
            CtxGenServerConfig(type="gen", hostname=gen_host, port=gen_port),
        ],
        hostname="127.0.0.1",
        port=public_port,
        # ctx: stateless (placed locally in the disagg server);
        # gen: stateful conversation router (placement delegated to coordinator).
        ctx_router_config=RouterConfig(type="round_robin", server_role=ServerRole.CONTEXT),
        gen_router_config=RouterConfig(type="conversation", server_role=ServerRole.GENERATION),
    )


class _CoordinatorThread:
    """Run a CoordinatorServer (DisaggCoordinatorService) in a uvicorn thread."""

    def __init__(self, config):
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        # The coordinator builds its own owner routers from config.
        self._coordinator = DisaggCoordinatorService(
            config, client_factory=lambda router, role, mr=1: _ReadinessClient(router)
        )
        self._impl = _UvicornThread(CoordinatorServer(self._coordinator).app, self.port)

    def __enter__(self):
        self._impl.__enter__()
        return self

    def __exit__(self, *a):
        self._impl.__exit__(*a)


async def _wait_healthy(url, timeout_s=30.0, request_auth_key=None):
    deadline = time.time() + timeout_s
    # A coordinator with a key answers only requests signed with it.
    async with make_coordinator_session(url, request_auth_key) as sess:
        while time.time() < deadline:
            try:
                async with sess.get(f"{url}/health", timeout=1) as r:
                    if r.status == 200:
                        return True
            except Exception:
                pass
            await asyncio.sleep(0.2)
    return False


def test_disagg_completion_e2e_through_coordinator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    with (
        _UvicornThread(_mock_worker_app("ctx"), _free_port()) as ctx,
        _UvicornThread(_mock_worker_app("gen"), _free_port()) as gen,
    ):
        ctx_url = f"127.0.0.1:{ctx.port}"
        gen_url = f"127.0.0.1:{gen.port}"
        public_port = _free_port()
        config = _make_config(ctx_url, gen_url, public_port)

        with _CoordinatorThread(config) as coord:
            assert asyncio.run(_wait_healthy(coord.url)), "coordinator never became healthy"

            disagg = OpenAIDisaggServer(config=config, coordinator_url=coord.url)
            with _UvicornThread(disagg.app, public_port) as server:
                base = f"http://127.0.0.1:{server.port}"
                assert asyncio.run(_wait_healthy(base)), "disagg server never became healthy"

                async def public_cluster_info():
                    async with aiohttp.ClientSession() as sess:
                        async with sess.get(f"{base}/cluster_info", timeout=10) as r:
                            assert r.status == 200, await r.text()
                            return await r.json()

                # Without internal_request_auth_key, the fleet's public /cluster_info
                # preserves the full response for backwards compatibility.
                info = asyncio.run(public_cluster_info())
                assert info["is_ready"] is True
                assert info["server_lists"] == {
                    "context": [ctx_url],
                    "generation": [gen_url],
                }

                async def drive():
                    async with aiohttp.ClientSession() as sess:
                        payload = {"model": "m", "prompt": "hello", "max_tokens": 8}
                        # X-Session-ID -> conversation_id, so the gen router
                        # (conversation) delegates placement to the coordinator.
                        headers = {"X-Session-ID": "conv-e2e"}
                        async with sess.post(
                            f"{base}/v1/completions", json=payload, headers=headers, timeout=30
                        ) as r:
                            assert r.status == 200, await r.text()
                            return await r.json()

                body = asyncio.run(drive())

    # The full ctx -> coordinator/select -> gen chain returned the gen text.
    assert body["choices"][0]["text"] == GEN_TEXT, body
    assert body["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "cluster_config",
    [
        DisaggClusterConfig("etcd://127.0.0.1:2379", "c", ca_cert="/ca.pem"),
        DisaggClusterConfig("http://127.0.0.1:18000", "c"),
    ],
)
def test_disagg_server_builds_only_an_http_cluster_storage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cluster_config: DisaggClusterConfig
) -> None:
    # The server serves an HTTP cluster storage itself; an etcd one is the coordinator's.
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    create_storage = mock.Mock()
    monkeypatch.setattr(openai_disagg_server, "create_cluster_storage", create_storage)
    config = _make_config("127.0.0.1:8001", "127.0.0.1:8002", _free_port())
    config.disagg_cluster_config = cluster_config
    OpenAIDisaggServer(config=config, coordinator_url="http://127.0.0.1:8003")
    if cluster_config.cluster_uri.startswith("etcd://"):
        create_storage.assert_not_called()
    else:
        create_storage.assert_called_once_with("http://127.0.0.1:18000", "c")


INTERNAL_REQUEST_AUTH_KEY = "test-internal-disagg-auth-key"


def _write_config(path, ctx_url, gen_url, public_port, num_workers=1):
    """A disagg config YAML: round-robin ctx, conversation gen (delegated)."""
    cfg = {
        "hostname": "127.0.0.1",
        "port": public_port,
        "num_workers": num_workers,
        "internal_request_auth_key": INTERNAL_REQUEST_AUTH_KEY,
        "context_servers": {
            "num_instances": 1,
            "urls": [ctx_url],
            "router": {"type": "round_robin"},
        },
        "generation_servers": {
            "num_instances": 1,
            "urls": [gen_url],
            "router": {"type": "conversation"},
        },
    }
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)


def _request_counter_values(metrics_text: str) -> dict[str, float]:
    requested_samples = {
        "total_requests_total",
        "nonstream_requests_total",
        "total_responses_total",
    }
    return {
        sample.name: sample.value
        for family in text_string_to_metric_families(metrics_text)
        for sample in family.samples
        if sample.name in requested_samples
    }


def test_disagg_completion_e2e_web_concurrency_4() -> None:
    """Exercise requests and Prometheus scrapes through a real CLI fleet.

    ``num_workers=4`` starts a coordinator and four disaggregated servers on the
    public port. Completions traverse fleet workers, the coordinator, and mock
    context/generation workers. Independent scrape connections can land on any
    fleet worker, and must all return the same deployment-wide request totals.
    """
    logger.set_level("info")  # trtllm logger defaults to "error"; show progress
    WORKERS = 4
    with (
        _UvicornThread(_mock_worker_app("ctx"), _free_port()) as ctx,
        _UvicornThread(_mock_worker_app("gen"), _free_port()) as gen,
    ):
        ctx_url = f"127.0.0.1:{ctx.port}"
        gen_url = f"127.0.0.1:{gen.port}"
        # port-1 is the coordinator, so pick a public port with room below it.
        public_port = _free_port()
        coord_port = public_port - 1

        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "disagg.yaml")
            _write_config(cfg_path, ctx_url, gen_url, public_port, WORKERS)

            env = dict(os.environ)
            # Unbuffered so the child's launch logs stream out live (else stdout
            # to a pipe is block-buffered and nothing shows until it exits).
            env["PYTHONUNBUFFERED"] = "1"
            # trtllm logger defaults to "error"; raise it so the coordinator/fleet
            # launch logs are visible in the streamed [cli] output.
            env["TLLM_LOG_LEVEL"] = "info"
            # The CLI parent must create a fresh directory for this deployment
            # and pass it to all frontend workers.
            env.pop("PROMETHEUS_MULTIPROC_DIR", None)
            # A plain HTTP fleet, never an MPI rank -- strip any launcher env so
            # the CLI's own strip is not even relied upon.
            for k in list(env):
                if k.startswith(
                    ("SLURM_", "PMIX_", "PMI_", "OMPI_", "UCX_", "I_MPI_", "HYDRA_", "MPI_")
                ):
                    env.pop(k)

            logger.info(
                f"mock ctx={ctx_url} gen={gen_url}; launching "
                f"`trtllm-serve disaggregated` num_workers={WORKERS}, "
                f"public={public_port} coordinator={coord_port}"
            )
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "tensorrt_llm.commands.serve",
                    "disaggregated",
                    "-c",
                    cfg_path,
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )

            # Stream the CLI child's stdout live (prefixed) so coordinator/fleet
            # startup is visible in real time instead of only at teardown.
            def _pump():
                for line in proc.stdout:
                    logger.info(f"[cli] {line.rstrip()}")

            pump = threading.Thread(target=_pump, daemon=True)
            pump.start()
            try:
                base = f"http://127.0.0.1:{public_port}"
                coord = f"http://127.0.0.1:{coord_port}"

                async def _wait_all():
                    # Both the coordinator (port-1) and the public fleet must be
                    # up before the fleet reports ready (fleet is_ready proxies
                    # the coordinator).
                    logger.info("waiting for coordinator health...")
                    # The coordinator answers only requests signed with the config's key.
                    assert await _wait_healthy(coord, 120.0, INTERNAL_REQUEST_AUTH_KEY), (
                        "coordinator never became healthy"
                    )
                    logger.info("coordinator healthy; waiting for fleet health...")
                    assert await _wait_healthy(base, 120.0), "disagg fleet never became healthy"
                    logger.info("fleet healthy")

                asyncio.run(_wait_all())

                async def drive():
                    # Separate concurrent connections allow SO_REUSEPORT to
                    # distribute requests across the four frontend processes.
                    async def complete(i):
                        connector = aiohttp.TCPConnector(force_close=True)
                        async with aiohttp.ClientSession(connector=connector) as sess:
                            payload = {"model": "m", "prompt": f"hello-{i}", "max_tokens": 8}
                            headers = {"X-Session-ID": f"conv-{i}"}
                            async with sess.post(
                                f"{base}/v1/completions", json=payload, headers=headers, timeout=30
                            ) as r:
                                assert r.status == 200, await r.text()
                                return (await r.json())["choices"][0]["text"]

                    return await asyncio.gather(*(complete(i) for i in range(8)))

                texts = asyncio.run(drive())
                assert all(t == GEN_TEXT for t in texts), texts
                logger.info(f"all {len(texts)} requests round-tripped to GEN_TEXT")

                async def scrape_metrics():
                    async def scrape():
                        connector = aiohttp.TCPConnector(force_close=True)
                        async with aiohttp.ClientSession(connector=connector) as sess:
                            async with sess.get(
                                f"{base}/prometheus/metrics",
                                headers={"Connection": "close"},
                                timeout=30,
                            ) as r:
                                assert r.status == 200, await r.text()
                                return _request_counter_values(await r.text())

                    # Each scrape uses a separate connection and can be handled
                    # by a different SO_REUSEPORT frontend process.
                    return await asyncio.gather(*(scrape() for _ in range(16)))

                scrape_values = asyncio.run(scrape_metrics())
                expected = {
                    "total_requests_total": len(texts),
                    "nonstream_requests_total": len(texts),
                    "total_responses_total": len(texts),
                }
                assert scrape_values == [expected] * len(scrape_values)
            finally:
                # Kill the whole process group: the CLI parent + coordinator +
                # all uvicorn workers. Terminating only proc leaves the workers
                # holding the stdout pipe open, so _pump never sees EOF.
                logger.info("terminating CLI process group")
                import signal

                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(pgid, signal.SIGKILL)
                    proc.wait()
                pump.join(timeout=10)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for trtllm-serve TLLM_ENGINE_ENDPOINT env routing and external custom-engine ASGI E2E."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from click.testing import CliRunner

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

_REPO_ROOT = Path(__file__).resolve().parents[4]


def test_serve_env_endpoint_validation_and_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Validate TLLM_ENGINE_ENDPOINT / timeout env vars with zero Click CLI option changes."""
    serve_mod = pytest.importorskip("tensorrt_llm.commands.serve")
    runner = CliRunner()

    # No new Click options added to `trtllm-serve`.
    param_names = {p.name for p in serve_mod.serve.params}
    assert "engine_endpoint" not in param_names
    assert "engine_ready_timeout" not in param_names
    assert "engine_control_timeout" not in param_names

    # Timeout env var without TLLM_ENGINE_ENDPOINT fails cleanly.
    res = runner.invoke(
        serve_mod.serve,
        [str(tmp_path)],
        env={"TLLM_ENGINE_READY_TIMEOUT": "30"},
    )
    assert res.exit_code != 0
    assert "TLLM_ENGINE_READY_TIMEOUT requires TLLM_ENGINE_ENDPOINT" in res.output

    # Empty or malformed endpoint fails cleanly.
    res_empty = runner.invoke(serve_mod.serve, [str(tmp_path)], env={"TLLM_ENGINE_ENDPOINT": ""})
    assert res_empty.exit_code != 0
    assert "TLLM_ENGINE_ENDPOINT must not be empty" in res_empty.output

    res_bad = runner.invoke(
        serve_mod.serve, [str(tmp_path)], env={"TLLM_ENGINE_ENDPOINT": "not-an-endpoint"}
    )
    assert res_bad.exit_code != 0
    assert "TLLM_ENGINE_ENDPOINT must be host:port" in res_bad.output

    # Non-positive / non-finite / empty timeout fails cleanly.
    for bad_timeout in ("", "   ", "0", "-5", "inf", "nan", "abc"):
        r_t = runner.invoke(
            serve_mod.serve,
            [str(tmp_path)],
            env={
                "TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051",
                "TLLM_ENGINE_CONTROL_TIMEOUT": bad_timeout,
            },
        )
        assert r_t.exit_code != 0, bad_timeout
        assert "TLLM_ENGINE_CONTROL_TIMEOUT must be a finite number greater than 0" in r_t.output

    # Malformed unix endpoints (bare unix:/// or whitespace) fail cleanly.
    for bad_ep in ("unix:///", "unix:/tmp/a b.sock", "unix:"):
        r_ep = runner.invoke(
            serve_mod.serve,
            [str(tmp_path)],
            env={"TLLM_ENGINE_ENDPOINT": bad_ep},
        )
        assert r_ep.exit_code != 0, bad_ep
        assert "TLLM_ENGINE_ENDPOINT must be host:port" in r_ep.output

    # Conflicting options rejected (including --post_processor_hook).
    res_grpc = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--grpc"],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_grpc.exit_code != 0
    assert "TLLM_ENGINE_ENDPOINT cannot be combined with --grpc" in res_grpc.output

    res_hook = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--post_processor_hook", "my.mod:hook"],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_hook.exit_code != 0
    assert "--post_processor_hook" in res_hook.output

    res_role = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--server_role", "context"],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_role.exit_code != 0
    assert "--server_role" in res_role.output

    # Valid env var dispatches to launch_engine_frontend with parsed timeouts.
    captured: dict[str, object] = {}

    def _fake_launch(**kwargs: object) -> None:
        captured.update(kwargs)

    launch_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.launch")
    monkeypatch.setattr(launch_mod, "launch_engine_frontend", _fake_launch)
    monkeypatch.setattr(serve_mod, "get_is_diffusion_only_model", lambda _m: False)

    res_ok = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--host", "127.0.0.1", "--port", "8123"],
        env={
            "TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051",
            "TLLM_ENGINE_READY_TIMEOUT": "45.5",
            "TLLM_ENGINE_CONTROL_TIMEOUT": "7.5",
        },
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert captured["endpoint"] == "127.0.0.1:50051"
    assert captured["ready_timeout"] == pytest.approx(45.5)
    assert captured["control_timeout"] == pytest.approx(7.5)
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8123


_STANDALONE_CUSTOM_ENGINE_SCRIPT = textwrap.dedent(
    """
    import asyncio
    import json
    import os
    import signal
    import sys
    import time
    import types
    from pathlib import Path

    repo_root = sys.argv[1]
    port_file = Path(sys.argv[2])
    state_file = Path(sys.argv[3])
    installed_pkg_root = sys.argv[4] if len(sys.argv) > 4 else ""

    # Expose only the contract package without importing heavy tensorrt_llm runtime.
    gen_in_checkout = os.path.join(
        repo_root, "tensorrt_llm", "contracts", "engine", "v1", "_generated"
    )
    pkg_root = (
        os.path.join(repo_root, "tensorrt_llm")
        if os.path.isdir(gen_in_checkout) or not installed_pkg_root
        else installed_pkg_root
    )
    pkg = types.ModuleType("tensorrt_llm")
    pkg.__path__ = [pkg_root]
    pkg.__version__ = "0.0.0-external-custom-engine"
    sys.modules["tensorrt_llm"] = pkg

    import grpc
    from grpc_health.v1 import health_pb2, health_pb2_grpc
    from tensorrt_llm.contracts.engine.v1 import bindings as pb
    from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec

    STATE = {"submitted_handles": [], "cancelled_handles": [], "logit_bias_counts": []}

    def _flush_state() -> None:
        state_file.write_text(json.dumps(STATE), encoding="utf-8")

    def _build_capabilities():
        return pb.capabilities_pb2.Capabilities(
            model=pb.capabilities_pb2.ModelCapabilities(
                engine_name="external-custom-engine",
                engine_build="0.1",
                vocab_size=32,
                max_seq_len=1024,
                max_num_tokens=1024,
                max_batch_size=16,
                eos_token_ids=[2],
                bos_token_id=1,
                pad_token_id=0,
            ),
            sampling=pb.capabilities_pb2.SamplingCapabilities(
                max_num_sequences=4,
                temperature=pb.capabilities_pb2.FloatParamDomain(
                    kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                    min_value=0.0,
                    max_value=2.0,
                ),
                top_p=pb.capabilities_pb2.FloatParamDomain(
                    kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                    min_value=0.0,
                    max_value=1.0,
                    min_exclusive=True,
                ),
                top_k=pb.capabilities_pb2.Uint32ParamDomain(
                    kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                    min_value=0,
                    max_value=32,
                ),
                logit_bias=pb.capabilities_pb2.LogitBiasCapability(supported=True, max_entries=16),
            ),
            stop=pb.capabilities_pb2.StopCapabilities(
                max_sequences=8,
                max_sequence_len=8,
            ),
            logprobs=pb.capabilities_pb2.LogprobsCapabilities(
                max_top_k=5,
                rank=False,
                modes=[pb.request_pb2.LOGPROBS_MODE_RAW],
            ),
            guided=pb.capabilities_pb2.GuidedDecodingCapabilities(kinds=[]),
            metrics=pb.capabilities_pb2.MetricsCapabilities(perf=True, iteration_stats=True),
        )

    def _make_limits():
        return pb.session_pb2.SessionLimits(
            max_rows_per_frame=64,
            max_frame_bytes=4 << 20,
            max_inflight_requests=64,
            max_submit_batch=16,
            max_submit_bytes=4 << 20,
            max_request_bytes=1 << 20,
            progress_interval_frames=2,
            progress_interval_ms=80,
            session_stall_timeout_ms=5000,
        )

    class _HealthServicer(health_pb2_grpc.HealthServicer):
        async def Check(self, request, context):
            return health_pb2.HealthCheckResponse(status=health_pb2.HealthCheckResponse.SERVING)

    class _ControlServicer(grpc_stubs.ControlServiceServicer):
        async def GetInfo(self, request, context):
            return pb.control_pb2.GetInfoResponse(
                capabilities=_build_capabilities(),
                server=pb.control_pb2.ServerRuntimeInfo(
                    version=pb.common_pb2.ProtocolVersion(
                        major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                    ),
                    host_build="external-custom-engine-0.1",
                ),
            )

        async def Health(self, request, context):
            return pb.control_pb2.HealthResponse(state=pb.control_pb2.HEALTH_STATE_SERVING)

        async def GetIterationStats(self, request, context):
            return pb.control_pb2.GetIterationStatsResponse()

    class _SessionServicer(grpc_stubs.SessionServiceServicer):
        async def Stream(self, request_iterator, context):
            first = await request_iterator.__anext__()
            if first.WhichOneof("payload") != "open":
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "expected open first")
                return
            await context.write(
                pb.session_pb2.ServerMessage(
                    accepted=pb.session_pb2.SessionAccepted(
                        version=pb.common_pb2.ProtocolVersion(
                            major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                        ),
                        session_id=101,
                        capabilities=_build_capabilities(),
                        limits=_make_limits(),
                        host_clock_ns=time.monotonic_ns(),
                    )
                )
            )
            seq = 0
            active_tasks = {}
            write_lock = asyncio.Lock()

            async def _send(msg):
                async with write_lock:
                    await context.write(msg)

            async def _produce(req, ack_to_piggyback):
                nonlocal seq
                handle = int(req.handle)
                prompt_tokens = list(req.prompt_tokens)
                max_tokens = (
                    int(req.stop.max_tokens)
                    if req.HasField("stop") and req.stop.max_tokens
                    else 3
                )
                slow = 25 in prompt_tokens
                emit = [10, 11, 12] if not slow else [10, 11, 12, 13, 10, 11, 12, 13]
                if max_tokens > 0:
                    emit = emit[:max_tokens]
                for idx, tid in enumerate(emit):
                    await asyncio.sleep(0.25 if slow else 0.005)
                    seq += 1
                    is_first = idx == 0
                    is_last = idx == len(emit) - 1
                    flags = 0
                    extra = None
                    if is_first:
                        flags |= wire_codec.ROW_FLAG_FIRST_ROW
                    if is_last:
                        flags |= wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE
                        flags |= wire_codec.ROW_FLAG_HAS_EXTRA
                        extra = pb.output_pb2.RowExtra(
                            final_info=pb.output_pb2.FinalInfo(
                                usage=pb.output_pb2.Usage(
                                    prompt_tokens=len(prompt_tokens),
                                    completion_tokens=len(emit),
                                )
                            )
                        )
                    fr = (
                        pb.common_pb2.FINISH_REASON_END_ID
                        if is_last
                        else pb.common_pb2.FINISH_REASON_NOT_FINISHED
                    )
                    frame = wire_codec.encode_frame(
                        [
                            wire_codec.FrameRow(
                                handle=handle,
                                seq=0,
                                tokens=[tid],
                                finish=fr,
                                row_flags=flags,
                                extra=extra,
                            )
                        ],
                        frame_seq=seq,
                        acks=[ack_to_piggyback] if (is_first and ack_to_piggyback) else (),
                    )
                    await _send(pb.session_pb2.ServerMessage(frame=frame))

            batch_seq = 0
            try:
                async for msg in request_iterator:
                    which = msg.WhichOneof("payload")
                    if which == "submit_batch":
                        batch_seq += 1
                        ack = pb.common_pb2.SubmitAck(batch_seq=batch_seq)
                        for idx, req in enumerate(msg.submit_batch.requests):
                            h = int(req.handle)
                            STATE["submitted_handles"].append(h)
                            STATE["logit_bias_counts"].append(
                                len(req.sampling.logit_bias) if req.HasField("sampling") else 0
                            )
                            _flush_state()
                            active_tasks[h] = asyncio.create_task(
                                _produce(req, ack if idx == 0 else None)
                            )
                    elif which == "cancel_batch":
                        for item in msg.cancel_batch.cancels:
                            h = int(item.handle)
                            STATE["cancelled_handles"].append(h)
                            _flush_state()
                            task = active_tasks.pop(h, None)
                            if task is not None and not task.done():
                                task.cancel()
            finally:
                for t in list(active_tasks.values()):
                    t.cancel()

    async def _main() -> None:
        server = grpc.aio.server()
        grpc_stubs.add_SessionServiceServicer_to_server(_SessionServicer(), server)
        grpc_stubs.add_ControlServiceServicer_to_server(_ControlServicer(), server)
        health_pb2_grpc.add_HealthServicer_to_server(_HealthServicer(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        _flush_state()
        port_file.write_text(str(port), encoding="utf-8")

        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop_event.set)
        await stop_event.wait()
        await server.stop(grace=1.0)

    asyncio.run(_main())
    """
)


class _SimpleChatTokenizer:
    name_or_path = "external-custom-engine-v1"

    def __init__(self) -> None:
        self._id_to_tok: dict[int, str] = {
            0: "<pad>",
            1: "<bos>",
            2: "<eos>",
            10: "Hello",
            11: " ",
            12: "world",
            13: "!",
            20: "user",
            21: "hi",
            25: "SLOW_STREAM",
        }
        self._tok_to_id: dict[str, int] = {v: k for k, v in self._id_to_tok.items()}
        self.eos_token_id = 2
        self.bos_token_id = 1
        self.pad_token_id = 0
        self.vocab_size = 32
        self.all_special_ids = [0, 1, 2]
        self.all_special_tokens = ["<pad>", "<bos>", "<eos>"]
        self.chat_template = (
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant: "
        )
        self.tokenizer = self

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False, **_kwargs: object) -> list[int]:
        out: list[int] = [self.bos_token_id] if add_special_tokens else []
        if "SLOW_STREAM" in text:
            out.append(25)
        for token in ("Hello", " ", "world", "!", "user", "hi"):
            if token in text:
                out.append(self._tok_to_id[token])
        return out or [21]

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
        spaces_between_special_tokens: bool = True,
    ) -> str:
        del spaces_between_special_tokens
        specials = {0, 1, 2}
        return "".join(
            self._id_to_tok.get(int(tid), f"<{tid}>")
            for tid in token_ids
            if not (skip_special_tokens and tid in specials)
        )

    def apply_chat_template(
        self,
        conversation: list[dict[str, object]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **_kwargs: object,
    ) -> str | list[int]:
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in conversation]
        if add_generation_prompt:
            parts.append("assistant:")
        rendered = "\n".join(parts)
        return self.encode(rendered) if tokenize else rendered

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._tok_to_id.get(token)


@contextmanager
def _spawn_external_custom_engine(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    import tensorrt_llm

    script_path = tmp_path / "external_custom_engine.py"
    port_file = tmp_path / "engine.port"
    state_file = tmp_path / "engine.state.json"
    script_path.write_text(_STANDALONE_CUSTOM_ENGINE_SCRIPT, encoding="utf-8")

    installed_pkg_root = str(Path(tensorrt_llm.__file__).resolve().parent)
    proc = subprocess.Popen(
        [
            sys.executable,
            str(script_path),
            str(_REPO_ROOT),
            str(port_file),
            str(state_file),
            installed_pkg_root,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5.0)
                raise RuntimeError(
                    f"External mock engine exited early (rc={proc.returncode}):\n{out}\n{err}"
                )
            if port_file.exists() and port_file.read_text(encoding="utf-8").strip():
                port = int(port_file.read_text(encoding="utf-8").strip())
                yield f"127.0.0.1:{port}", state_file
                return
            time.sleep(0.05)
        raise TimeoutError("Timed out waiting for external custom engine subprocess to bind")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


def test_external_custom_engine_subprocess_openai_asgi_e2e(tmp_path: Path) -> None:
    """Attach ServeEngineLLM + OpenAIServer to a standalone external trtllm.engine.v1 subprocess."""
    facade_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.facade")
    openai_server_mod = pytest.importorskip("tensorrt_llm.serve.openai_server")
    ServeEngineLLM = facade_mod.ServeEngineLLM
    adapt_server = facade_mod.adapt_server
    OpenAIServer = openai_server_mod.OpenAIServer

    with _spawn_external_custom_engine(tmp_path) as (endpoint, state_file):

        async def _run_e2e() -> None:
            tok = _SimpleChatTokenizer()
            facade_args = SimpleNamespace(
                trust_remote_code=False,
                reasoning_parser=None,
                return_perf_metrics=False,
                perf_metrics_output_dir=None,
                enable_chunked_prefill=False,
                kv_cache_config=None,
                extended_runtime_perf_knob_config=None,
                speculative_config=None,
                max_batch_size=16,
                max_beam_width=1,
                max_seq_len=1024,
                max_num_tokens=1024,
                num_postprocess_workers=0,
                postprocess_tokenizer_dir=None,
                enable_iter_perf_stats=False,
                enable_iter_req_stats=False,
                garbage_collection_gen0_threshold=None,
                gather_generation_logits=False,
                backend="pytorch",
                guided_decoding_backend=None,
                num_serve_frontends=1,
                serve_frontend_affinity_port_stride=0,
                sleep_config=None,
                env_overrides={},
            )

            def _simple_input_processor(
                inputs: Mapping[str, object], _sampling_params: object
            ) -> tuple[list[int], dict[str, object]]:
                return tok.encode(str(inputs.get("prompt", "")), add_special_tokens=False), {}

            facade = ServeEngineLLM(
                endpoint=endpoint,
                args=facade_args,
                tokenizer=tok,
                input_processor=_simple_input_processor,
                ready_timeout=15.0,
                control_timeout=10.0,
                check_tokenizer_fingerprint=False,
            )
            server = OpenAIServer(
                generator=facade,
                model="external-custom-engine-v1",
                tool_parser=None,
                server_role=None,
                metadata_server_cfg=None,
                chat_template=tok.chat_template,
            )
            adapt_server(server, facade)

            await facade.start(wait_ready=True)
            transport = httpx.ASGITransport(app=server.app)
            try:
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://testserver", timeout=20.0
                ) as client:
                    # 1. /health and /server_info
                    assert (await client.get("/health")).status_code == 200
                    r_info = await client.get("/server_info")
                    assert r_info.status_code == 200
                    engine_block = r_info.json()["engine"]
                    assert engine_block["kind"] == "trtllm.engine.v1"
                    assert engine_block["transport"] == "tcp"
                    assert engine_block["connected"] is True
                    assert "endpoint" not in engine_block
                    assert "session_id" not in engine_block

                    # 2. Non-streaming /v1/completions
                    r_comp = await client.post(
                        "/v1/completions",
                        json={
                            "model": "external-custom-engine-v1",
                            "prompt": "Hello",
                            "max_tokens": 3,
                            "temperature": 0.0,
                        },
                    )
                    assert r_comp.status_code == 200, r_comp.text
                    assert r_comp.json()["choices"][0]["text"] == "Hello world"

                    # 3. Non-streaming /v1/chat/completions
                    r_chat = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "external-custom-engine-v1",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 3,
                            "temperature": 0.0,
                        },
                    )
                    assert r_chat.status_code == 200, r_chat.text
                    assert r_chat.json()["choices"][0]["message"]["content"] == "Hello world"

                    # 4. Streaming /v1/chat/completions SSE
                    streamed: list[str] = []
                    saw_done = False
                    async with client.stream(
                        "POST",
                        "/v1/chat/completions",
                        json={
                            "model": "external-custom-engine-v1",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 3,
                            "temperature": 0.0,
                            "stream": True,
                        },
                    ) as resp:
                        assert resp.status_code == 200
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            payload = line[len("data:") :].strip()
                            if payload == "[DONE]":
                                saw_done = True
                                break
                            delta = json.loads(payload)["choices"][0].get("delta", {})
                            if delta.get("content"):
                                streamed.append(delta["content"])
                    assert saw_done and "".join(streamed) == "Hello world"

                    # 5. /v1/responses works cleanly
                    r_resp = await client.post(
                        "/v1/responses",
                        json={
                            "model": "external-custom-engine-v1",
                            "input": "hi",
                            "max_output_tokens": 3,
                            "temperature": 0.0,
                        },
                    )
                    assert r_resp.status_code == 200, r_resp.text
                    assert r_resp.json().get("status") == "completed"

                    # 6. Unsupported capability fails fast with HTTP 400
                    r_unsup = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "external-custom-engine-v1",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 3,
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "s",
                                    "schema": {
                                        "type": "object",
                                        "properties": {"ok": {"type": "boolean"}},
                                    },
                                },
                            },
                        },
                    )
                    assert r_unsup.status_code == 400, r_unsup.text

                    # 7. Client abort propagates CancelBatch to external engine
                    req_out = facade.generate_async(
                        {"prompt_token_ids": [25, 21]},
                        sampling_params=SimpleNamespace(
                            max_tokens=8,
                            n=1,
                            detokenize=True,
                            end_id=2,
                            pad_id=0,
                            skip_special_tokens=True,
                            spaces_between_special_tokens=True,
                            include_stop_str_in_output=False,
                        ),
                        streaming=True,
                    )
                    first_chunk = await asyncio.wait_for(
                        req_out.__aiter__().__anext__(), timeout=10.0
                    )
                    assert first_chunk.outputs[0].token_ids
                    req_out.abort()
                    deadline = time.monotonic() + 5.0
                    cancelled: list[int] = []
                    while time.monotonic() < deadline:
                        cancelled = json.loads(state_file.read_text(encoding="utf-8"))[
                            "cancelled_handles"
                        ]
                        if cancelled:
                            break
                        await asyncio.sleep(0.05)
                    assert cancelled, "Expected CancelBatch handle on external engine"

                    # 7b. Unsupported control endpoints return HTTP 501 instead of 500 AttributeError
                    for method, path in (
                        ("GET", "/v1/data_transceiver_state"),
                        ("POST", "/start_profile"),
                        ("POST", "/stop_profile"),
                    ):
                        r_501 = await client.request(method, path)
                        assert r_501.status_code == 501, (
                            method,
                            path,
                            r_501.status_code,
                            r_501.text,
                        )

                    # 8. /server_info reflects live session disconnected state
                    await facade.session.close(cancel_inflight=True)
                    r_disc = await client.get("/server_info")
                    assert r_disc.status_code == 200
                    assert r_disc.json()["engine"]["connected"] is False
            finally:
                await facade.aclose()

        asyncio.run(_run_e2e())


def test_self_review_regressions_perf_metrics_redaction_and_logprobs() -> None:
    """Regression coverage for _PerfTimingMetrics schema, address redaction, and topk logprob order."""
    facade_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.facade")
    errors_mod = pytest.importorskip("tensorrt_llm.llmapi.engine_client.grpc.errors")
    perf_mod = pytest.importorskip("tensorrt_llm.serve.perf_metrics")

    # 1. _PerfTimingMetrics satisfies perf_metrics.build_request_metrics_record without AttributeError.
    tm = facade_mod._PerfTimingMetrics()
    assert tm.kv_cache_transfer_start is None
    assert tm.kv_cache_transfer_end is None
    assert tm.kv_cache_size == 0
    fake_res = SimpleNamespace(
        outputs=[
            SimpleNamespace(
                request_perf_metrics=facade_mod._PerfMetrics(
                    timing_metrics=tm,
                    first_iter=1,
                    last_iter=2,
                )
            )
        ]
    )
    record = perf_mod.build_request_metrics_record(fake_res)
    assert record is not None
    assert record["phases"]["server"]["timing_metrics"]["kv_cache_size"] == 0

    # 2. redact_addresses strips bare UDS paths, IPv4:port, and [IPv6]:port.
    assert "<engine>" in errors_mod.redact_addresses(
        "failed to open /run/trtllm/engine.sock", "unix:///run/trtllm/engine.sock"
    )
    assert "/run/trtllm/engine.sock" not in errors_mod.redact_addresses(
        "failed to open /run/trtllm/engine.sock", "unix:///run/trtllm/engine.sock"
    )
    redacted_ip = errors_mod.redact_addresses("peer 10.20.30.40:50051 and [::1]:8000 failed")
    assert "10.20.30.40:50051" not in redacted_ip
    assert "[::1]:8000" not in redacted_ip

    # 3. _format_token_logprob preserves topk rank ordering with sampled token fallback.
    formatted = facade_mod._format_token_logprob(
        token_id=99,
        sampled_lp=-2.5,
        rank=4,
        topk=[(10, -0.1), (20, -0.5)],
        simple=False,
    )
    assert list(formatted.keys()) == [10, 20, 99]
    assert formatted[10].rank == 1
    assert formatted[20].rank == 2
    assert formatted[99].rank == 4

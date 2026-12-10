# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for trtllm-serve TLLM_ENGINE_ENDPOINT env routing and external custom-engine ASGI E2E."""

from __future__ import annotations

import asyncio
import contextlib
import json
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import httpx
import pytest
from click.testing import CliRunner

import tensorrt_llm
from tensorrt_llm.commands import serve as serve_mod
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.inputs.media_io import BaseMediaIO
from tensorrt_llm.llmapi.engine_client.grpc import errors as errors_mod
from tensorrt_llm.llmapi.engine_client.grpc.frame_decoder import DecodedRow
from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import MappedRequest
from tensorrt_llm.llmapi.engine_client.grpc.session import RequestStream
from tensorrt_llm.llmapi.llm_args import MemoryMonitorConfig
from tensorrt_llm.serve import openai_server as openai_server_mod
from tensorrt_llm.serve import perf_metrics as perf_mod
from tensorrt_llm.serve.grpc_frontend import facade as facade_mod
from tensorrt_llm.serve.grpc_frontend import launch as launch_mod
from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

_REPO_ROOT = Path(__file__).resolve().parents[4]


def test_serve_env_endpoint_validation_and_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Validate TLLM_ENGINE_ENDPOINT / timeout env vars with zero Click CLI option changes."""
    for env_var in (
        "TLLM_ENGINE_ENDPOINT",
        "TLLM_ENGINE_READY_TIMEOUT",
        "TLLM_ENGINE_CONTROL_TIMEOUT",
    ):
        monkeypatch.delenv(env_var, raising=False)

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

    # Malformed unix, ipv4, and ipv6 endpoints fail cleanly.
    for bad_ep in (
        "unix:///",
        "unix:/tmp/a b.sock",
        "unix:",
        "ipv4:localhost:50051",
        "ipv4:999.0.0.1:50051",
        "ipv6:127.0.0.1:50051",
        "ipv6:::1:50051",
    ):
        r_ep = runner.invoke(
            serve_mod.serve,
            [str(tmp_path)],
            env={"TLLM_ENGINE_ENDPOINT": bad_ep},
        )
        assert r_ep.exit_code != 0, bad_ep
        assert "TLLM_ENGINE_ENDPOINT must be host:port" in r_ep.output

    # Conflicting options rejected (including --post_processor_hook and --generation-config auto).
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

    res_embeds = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--enable_prompt_embeds"],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_embeds.exit_code != 0
    assert "--enable_prompt_embeds" in res_embeds.output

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

    monkeypatch.setattr(launch_mod, "launch_engine_frontend", _fake_launch)
    monkeypatch.setattr(serve_mod, "get_is_diffusion_only_model", lambda _m: False)

    res_gen_auto = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--generation-config", "auto"],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_gen_auto.exit_code != 0
    assert "generation_config='auto'" in res_gen_auto.output

    # YAML quoted integer scalars ("1"/"0") are accepted, while malformed values are rejected cleanly.
    good_yaml = tmp_path / "quoted_ok.yaml"
    good_yaml.write_text(
        'num_serve_frontends: "1"\nnum_postprocess_workers: "0"\nmax_beam_width: "1"\n',
        encoding="utf-8",
    )
    captured.clear()
    res_quoted_ok = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(good_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_quoted_ok.exit_code == 0, res_quoted_ok.output
    assert captured["endpoint"] == "127.0.0.1:50051"

    bad_yaml = tmp_path / "malformed_int.yaml"
    bad_yaml.write_text('num_postprocess_workers: "abc"\n', encoding="utf-8")
    res_bad_int = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(bad_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_bad_int.exit_code != 0
    assert "TLLM_ENGINE_ENDPOINT requires integer num_postprocess_workers" in res_bad_int.output

    bad_bool_yaml = tmp_path / "bool_int.yaml"
    bad_bool_yaml.write_text("max_beam_width: true\n", encoding="utf-8")
    res_bad_bool = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(bad_bool_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_bad_bool.exit_code != 0
    assert "TLLM_ENGINE_ENDPOINT requires integer max_beam_width" in res_bad_bool.output

    captured.clear()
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
    support_json_schema = len(sys.argv) > 5 and sys.argv[5] == "1"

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

    STATE = {
        "submitted_handles": [],
        "cancelled_handles": [],
        "cancelled_reasons": [],
        "logit_bias_counts": [],
        "guided_schemas": [],
    }

    def _atomic_write_text(path: Path, text: str) -> None:
        tmp_path = path.with_name(f"{path.name}.tmp")
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)

    def _flush_state() -> None:
        _atomic_write_text(state_file, json.dumps(STATE))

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
            guided=pb.capabilities_pb2.GuidedDecodingCapabilities(
                kinds=[pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_SCHEMA]
                if support_json_schema
                else [],
            ),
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
            return pb.control_pb2.GetIterationStatsResponse(
                stats=[
                    pb.stats_pb2.IterationStats(
                        iter=1,
                        iter_latency_ms=1.5,
                        new_active_requests_queue_latency_ms=float("nan"),
                        num_active_requests=1,
                        rank=0,
                    ),
                    pb.stats_pb2.IterationStats(
                        iter=1,
                        iter_latency_ms=2.5,
                        num_active_requests=2,
                        rank=1,
                    ),
                ]
            )

        async def GetKvCapacity(self, request, context):
            return pb.control_pb2.KvCapacityResponse(
                max_blocks=64,
                tokens_per_block=32,
                max_tokens=2048,
                host_blocks=16,
            )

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
                emit = [10, 11, 12, 2] if not slow else [10, 11, 12, 13, 10, 11, 12, 13]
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
                    if is_last:
                        fr = (
                            pb.common_pb2.FINISH_REASON_END_ID
                            if tid == 2
                            else pb.common_pb2.FINISH_REASON_LENGTH
                        )
                    else:
                        fr = pb.common_pb2.FINISH_REASON_NOT_FINISHED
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
                            STATE["guided_schemas"].append(
                                req.guided.json_schema if req.HasField("guided") else None
                            )
                            _flush_state()
                            active_tasks[h] = asyncio.create_task(
                                _produce(req, ack if idx == 0 else None)
                            )
                    elif which == "cancel_batch":
                        for item in msg.cancel_batch.cancels:
                            h = int(item.handle)
                            STATE["cancelled_handles"].append(h)
                            STATE["cancelled_reasons"].append(int(item.reason))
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
        _atomic_write_text(port_file, str(port))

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
def _spawn_external_custom_engine(
    tmp_path: Path, *, support_json_schema: bool = False
) -> Iterator[tuple[str, Path]]:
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
            "1" if support_json_schema else "0",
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
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
        finally:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(OSError, ValueError):
                        stream.close()


def _teardown_openai_server(server: object) -> None:
    """Release OpenAIServer thread pools and restore BaseMediaIO executor cleanly."""
    media_pool = getattr(server, "_media_load_executor", None)
    if media_pool is not None:
        with contextlib.suppress(Exception):
            BaseMediaIO.clear_executor(media_pool)
    for attr in ("_metrics_stats_executor", "_media_load_executor", "_input_proc_executor"):
        pool = getattr(server, attr, None)
        if pool is not None:
            with contextlib.suppress(Exception):
                pool.shutdown(wait=True, cancel_futures=True)


def test_external_custom_engine_subprocess_openai_asgi_e2e(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Attach ServeEngineLLM + OpenAIServer to a standalone external trtllm.engine.v1 subprocess."""
    ServeEngineLLM = facade_mod.ServeEngineLLM
    adapt_server = facade_mod.adapt_server
    OpenAIServer = openai_server_mod.OpenAIServer

    runtime_control_key = "test-runtime-control-secret-key"
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", runtime_control_key)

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
                garbage_collection_gen0_threshold=20000,
                gather_generation_logits=False,
                backend="pytorch",
                guided_decoding_backend=None,
                num_serve_frontends=1,
                serve_frontend_affinity_port_stride=None,
                memory_monitor_config=MemoryMonitorConfig(mode="full"),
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
            try:
                adapt_server(server, facade)

                # Verify adapt_server 501 routes do not leak a synthetic `?_msg` query param in OpenAPI.
                openapi_paths = server.app.openapi().get("paths", {})
                for route_path, method_key in (
                    ("/start_profile", "post"),
                    ("/stop_profile", "post"),
                    ("/memory_report", "get"),
                ):
                    op = openapi_paths.get(route_path, {}).get(method_key, {})
                    param_names = {p.get("name") for p in op.get("parameters", [])}
                    assert "_msg" not in param_names, (route_path, param_names)

                await facade.start(wait_ready=True, start_health_watcher=False)
                transport = httpx.ASGITransport(app=server.app)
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

                    # 5. /v1/responses works cleanly and ignores undeclared extra logit_bias;
                    #    unsupported thinking_token_budget and top_logprobs > 0 fail 400 before
                    #    polluting conversation_store.
                    r_resp = await client.post(
                        "/v1/responses",
                        json={
                            "model": "external-custom-engine-v1",
                            "input": "hi",
                            "max_output_tokens": 8,
                            "temperature": 0.0,
                            "logit_bias": "not-a-mapping",
                        },
                    )
                    assert r_resp.status_code == 200, r_resp.text
                    resp_body = r_resp.json()
                    assert resp_body.get("status") == "completed"
                    prev_resp_id = str(resp_body["id"])
                    state_after_resp = json.loads(state_file.read_text(encoding="utf-8"))
                    assert state_after_resp["logit_bias_counts"][-1] == 0

                    history_before = list(
                        await server.conversation_store.get_conversation_history(prev_resp_id)
                    )
                    resp_count_before = len(server.conversation_store.responses)
                    r_think = await client.post(
                        "/v1/responses",
                        json={
                            "model": "external-custom-engine-v1",
                            "input": "follow-up-think",
                            "previous_response_id": prev_resp_id,
                            "thinking_token_budget": 16,
                            "max_output_tokens": 3,
                        },
                    )
                    assert r_think.status_code == 400, r_think.text
                    assert "thinking_token_budget" in r_think.text

                    r_toplp = await client.post(
                        "/v1/responses",
                        json={
                            "model": "external-custom-engine-v1",
                            "input": "follow-up-logprobs",
                            "previous_response_id": prev_resp_id,
                            "top_logprobs": 2,
                            "max_output_tokens": 3,
                        },
                    )
                    assert r_toplp.status_code == 400, r_toplp.text
                    assert "top_logprobs" in r_toplp.text
                    assert (
                        list(await server.conversation_store.get_conversation_history(prev_resp_id))
                        == history_before
                    )
                    assert len(server.conversation_store.responses) == resp_count_before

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

                    # 7b. Unsupported control endpoints return HTTP 501; /memory_report keeps auth dep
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
                    r_mem_unauth = await client.get("/memory_report")
                    assert r_mem_unauth.status_code == 401, r_mem_unauth.text
                    auth_headers = build_runtime_control_auth_headers(
                        runtime_control_key, "GET", "/memory_report", b""
                    )
                    r_mem_auth = await client.get("/memory_report", headers=auth_headers)
                    assert r_mem_auth.status_code == 501, r_mem_auth.text

                    # 8. /server_info reflects live session disconnected state
                    await facade.session.close(cancel_inflight=True)
                    r_disc = await client.get("/server_info")
                    assert r_disc.status_code == 200
                    assert r_disc.json()["engine"]["connected"] is False
            finally:
                try:
                    await facade.aclose()
                finally:
                    _teardown_openai_server(server)

        asyncio.run(_run_e2e())


def test_self_review_regressions_perf_metrics_redaction_and_logprobs() -> None:
    """Regression coverage for _PerfTimingMetrics schema, address redaction, and topk logprob order."""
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

    # 2. redact_addresses strips bare UDS paths, IPv4:port, and [IPv6]:port without corrupting words.
    assert "<engine>" in errors_mod.redact_addresses(
        "failed to open /run/trtllm/engine.sock", "unix:///run/trtllm/engine.sock"
    )
    assert "/run/trtllm/engine.sock" not in errors_mod.redact_addresses(
        "failed to open /run/trtllm/engine.sock", "unix:///run/trtllm/engine.sock"
    )
    redacted_ip = errors_mod.redact_addresses("peer 10.20.30.40:50051 and [::1]:8000 failed")
    assert "10.20.30.40:50051" not in redacted_ip
    assert "[::1]:8000" not in redacted_ip
    assert (
        errors_mod.redact_addresses("unsupported option on port:50051", "port:50051")
        == "unsupported option on <engine>"
    )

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


def test_seq_detokenizer_fallback_stop_holdback_freeze_and_stop_collision() -> None:
    """Fallback _SeqDetokenizer holds back partial stop prefixes, freezes after match, and keeps colliding stops."""
    tok = _SimpleChatTokenizer()

    detok = facade_mod._SeqDetokenizer(
        tok,
        detokenize=True,
        skip_special_tokens=True,
        spaces_between_special_tokens=True,
        stop_strings=[" world!"],
        include_stop_str_in_output=False,
        min_tokens=0,
    )
    assert detok.step([10]) == "Hello"
    # " " and " world" are proper prefixes of " world!" -> must be held back during streaming.
    assert detok.step([11]) == "Hello"
    assert detok.step([12]) == "Hello"
    # "!" completes " world!" -> stop matched, text stays "Hello", subsequent tokens freeze.
    assert detok.step([13]) == "Hello"
    assert detok.stop_match_str == " world!"
    assert detok.stop_match_token_index == 3
    assert detok.step([10, 11, 12]) == "Hello"
    assert detok.finish() == "Hello"

    # When a stop string encodes to the same token ID as a stop_token_id, ServeEngineRequestOutput
    # still populates _stop_strs from sampling_params.stop and triggers frontend stop matching.
    class _FakeStream:
        def __init__(self) -> None:
            self.cancelled_reasons: list[int] = []

        def cancel(self, reason: int = 0) -> None:
            self.cancelled_reasons.append(int(reason))

    fake_stream = _FakeStream()
    fake_facade = SimpleNamespace(tokenizer=tok)
    req = pb.request_pb2.Request(
        handle=1,
        prompt_tokens=[21],
        phase=pb.common_pb2.PHASE_AGGREGATED,
        stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=8),
    )
    # Simulate RequestMapper deduplicating stop_token_ids=[12] before stop=["world"].
    mapped = MappedRequest(request=req, stop_sequence_entries=[(12, (12,))])
    sp = SimpleNamespace(
        n=1,
        best_of=1,
        detokenize=True,
        stop=["world"],
        stop_token_ids=[12],
        include_stop_str_in_output=False,
        skip_special_tokens=True,
        spaces_between_special_tokens=True,
    )
    req_out = facade_mod.ServeEngineRequestOutput(
        facade=cast(facade_mod.ServeEngineLLM, fake_facade),
        request_id="req-stop-collision",
        prompt_token_ids=[21],
        sampling_params=sp,
        mapped=mapped,
        stream=cast(RequestStream, fake_stream),
        streaming=True,
    )
    assert req_out._stop_strs == ["world"]

    req_out._apply_decoded_row(
        DecodedRow(
            frame_seq=1,
            iter_first=1,
            iter_last=1,
            handle=1,
            seq=0,
            tokens=[10, 12],
            replace_from=wire_codec.NO_REPLACE_FROM,
            all_token_ids=[10, 12],
            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
            stop_index=wire_codec.NO_STOP_INDEX,
            cum_logprob=None,
            decoding_iter=1,
            cached_tokens=0,
        )
    )
    assert req_out.outputs[0].text == "Hello"
    assert fake_stream.cancelled_reasons == [pb.common_pb2.CANCEL_REASON_STOP_STRING]

    # Subsequent row after frontend stop match must remain frozen.
    req_out._apply_decoded_row(
        DecodedRow(
            frame_seq=2,
            iter_first=2,
            iter_last=2,
            handle=1,
            seq=0,
            tokens=[13],
            replace_from=wire_codec.NO_REPLACE_FROM,
            all_token_ids=[10, 12, 13],
            finish=pb.common_pb2.FINISH_REASON_CANCELLED,
            row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
            stop_index=wire_codec.NO_STOP_INDEX,
            cum_logprob=None,
            decoding_iter=2,
            cached_tokens=0,
        )
    )
    assert req_out.outputs[0].text == "Hello"
    assert req_out.outputs[0].finish_reason == "stop"
    assert req_out.outputs[0].stop_reason == "world"


def test_grpc_proxy_e2e_against_external_custom_engine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End-to-end test of GenerationExecutorGrpcProxy against the standalone custom engine."""
    from tensorrt_llm.executor import (
        EngineDeadError,
        GenerationExecutor,
        GenerationRequest,
        PostprocWorkerConfig,
    )
    from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineUnsupportedError
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
    from tensorrt_llm.llmapi.llm import RequestOutput
    from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams

    tok = _SimpleChatTokenizer()

    with _spawn_external_custom_engine(tmp_path) as (endpoint, state_file):
        # Verify GenerationExecutor.create() dispatches on TLLM_ENGINE_ENDPOINT and rejects
        # postproc workers.
        monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", endpoint)
        with pytest.raises(ValueError, match="num_postprocess_workers"):
            GenerationExecutor.create(
                tokenizer=tok,
                postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=1),
            )

        created = GenerationExecutor.create(
            tokenizer=tok,
            is_llm_executor=True,
        )
        assert isinstance(created, GenerationExecutorGrpcProxy)
        created.shutdown()
        monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)

        proxy = GenerationExecutorGrpcProxy(
            endpoint,
            tokenizer=tok,
            is_llm_executor=True,
            ready_timeout=15.0,
            control_timeout=5.0,
            check_tokenizer_fingerprint=False,
            start_health_watcher=False,
        )
        try:
            assert proxy.check_health() is True

            # 1. Greedy non-streaming generate
            sp_greedy = SamplingParams(max_tokens=4, temperature=0.0, end_id=2, pad_id=0)
            res_greedy = proxy.submit(
                GenerationRequest(prompt_token_ids=[21], sampling_params=sp_greedy, streaming=False)
            )
            out_greedy = RequestOutput._from_generation_result(res_greedy, "hi", tok)
            out_greedy.result(timeout=10.0)
            assert out_greedy.finished is True
            assert out_greedy.outputs[0].token_ids == [10, 11, 12, 2]
            assert out_greedy.outputs[0].text == "Hello world"
            assert out_greedy.outputs[0].finish_reason == "stop"

            # 2. Streaming generate (sync + async) with bounded waits
            sp_stream = SamplingParams(max_tokens=3, temperature=0.0, end_id=2, pad_id=0)
            res_stream = proxy.submit(
                GenerationRequest(prompt_token_ids=[21], sampling_params=sp_stream, streaming=True)
            )
            out_stream = RequestOutput._from_generation_result(res_stream, "hi", tok)
            chunks: list[str] = []
            while not out_stream.finished:
                out_stream._result_step(timeout=10.0)
                if out_stream.outputs[0].text_diff:
                    chunks.append(out_stream.outputs[0].text_diff)
            assert "".join(chunks) == "Hello world"
            assert out_stream.outputs[0].finish_reason == "length"

            async def _run_async_stream() -> str:
                req = GenerationRequest(
                    prompt_token_ids=[21],
                    sampling_params=SamplingParams(
                        max_tokens=3, temperature=0.0, end_id=2, pad_id=0
                    ),
                    streaming=True,
                )
                r = proxy.submit(req)
                ro = RequestOutput._from_generation_result(r, "hi", tok)
                parts: list[str] = []
                async for item in ro:
                    if item.outputs[0].text_diff:
                        parts.append(item.outputs[0].text_diff)
                return "".join(parts)

            assert asyncio.run(asyncio.wait_for(_run_async_stream(), timeout=10.0)) == "Hello world"

            # 3. Stop string -> finish_reason == "stop" and CancelBatch(CANCEL_REASON_STOP_STRING)
            sp_stop = SamplingParams(
                max_tokens=8,
                temperature=0.0,
                end_id=2,
                pad_id=0,
                stop=["world"],
                include_stop_str_in_output=False,
            )
            sp_stop._setup(tok, None, None)
            res_stop = proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[25, 21], sampling_params=sp_stop, streaming=True
                )
            )
            stop_handle = proxy._client_to_handle.get(res_stop.id)
            out_stop = RequestOutput._from_generation_result(res_stop, "SLOW_STREAM hi", tok)
            out_stop.result(timeout=10.0)
            assert out_stop.outputs[0].finish_reason == "stop"
            assert out_stop.outputs[0].stop_reason == "world"
            assert out_stop.outputs[0].text == "Hello "
            assert out_stop.aborted() is True

            deadline = time.monotonic() + 5.0
            stop_pairs: list[tuple[int, int]] = []
            while time.monotonic() < deadline:
                state_data = json.loads(state_file.read_text(encoding="utf-8"))
                stop_pairs = list(
                    zip(state_data["cancelled_handles"], state_data["cancelled_reasons"])
                )
                if any(
                    (stop_handle is None or h == stop_handle)
                    and r == pb.common_pb2.CANCEL_REASON_STOP_STRING
                    for h, r in stop_pairs
                ):
                    break
                time.sleep(0.05)
            assert any(
                (stop_handle is None or h == stop_handle)
                and r == pb.common_pb2.CANCEL_REASON_STOP_STRING
                for h, r in stop_pairs
            )

            # 4. Capability-rejected param raises ValueError immediately
            sp_bad = SamplingParams(
                max_tokens=4,
                temperature=0.0,
                end_id=2,
                pad_id=0,
                guided_decoding=GuidedDecodingParams(json_object=True),
            )
            with pytest.raises(ValueError):
                proxy.submit(
                    GenerationRequest(
                        prompt_token_ids=[21], sampling_params=sp_bad, streaming=False
                    )
                )
            # Explicit non-default priority is still rejected when engine lacks priority support.
            with pytest.raises(ValueError, match="priority"):
                proxy.submit(
                    GenerationRequest(
                        prompt_token_ids=[21],
                        sampling_params=sp_greedy,
                        streaming=False,
                        priority=0.9,
                    )
                )

            # 5. Explicit client abort sends CANCEL_REASON_CLIENT_DISCONNECTED for that handle
            prev_cancels = len(
                json.loads(state_file.read_text(encoding="utf-8"))["cancelled_handles"]
            )
            sp_slow = SamplingParams(max_tokens=8, temperature=0.0, end_id=2, pad_id=0)
            res_abort = proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[25, 21], sampling_params=sp_slow, streaming=True
                )
            )
            abort_handle = proxy._client_to_handle.get(res_abort.id)
            res_abort._result_step(timeout=10.0)
            assert res_abort.outputs[0].token_ids
            res_abort.abort()
            deadline = time.monotonic() + 5.0
            new_cancel_pairs: list[tuple[int, int]] = []
            while time.monotonic() < deadline:
                state_after_abort = json.loads(state_file.read_text(encoding="utf-8"))
                handles = state_after_abort["cancelled_handles"]
                reasons = state_after_abort["cancelled_reasons"]
                if len(handles) > prev_cancels:
                    new_cancel_pairs = list(zip(handles[prev_cancels:], reasons[prev_cancels:]))
                    break
                time.sleep(0.05)
            assert new_cancel_pairs
            assert any(
                (abort_handle is None or h == abort_handle)
                and r == pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
                for h, r in new_cancel_pairs
            )

            # 6. get_stats / aget_stats (NaN stripped, per-rank dedupe), kv capacity/events, and 501s
            stats = proxy.get_stats(timeout=2.0)
            assert len(stats) == 2
            assert {s["attentionDpRank"] for s in stats} == {0, 1}
            rank0_stat = next(s for s in stats if s["attentionDpRank"] == 0)
            assert "newActiveRequestsQueueLatencyMS" not in rank0_stat
            # Repeat call deduplicates already-seen (rank, iter) entries.
            assert proxy.get_stats(timeout=1.0) == []
            assert proxy.get_stats(timeout=None) == []

            async def _drain_aget_stats() -> list[dict[str, object]]:
                return [entry async for entry in proxy.aget_stats(timeout=1.0)]

            assert asyncio.run(_drain_aget_stats()) == []

            async def _drain_aget_stats_none() -> list[dict[str, object]]:
                return [entry async for entry in proxy.aget_stats(timeout=None)]

            assert asyncio.run(_drain_aget_stats_none()) == []

            assert proxy.get_kv_events(timeout=1.0) == []

            async def _drain_kv_events() -> list[dict[str, object]]:
                return [ev async for ev in proxy.aget_kv_events(timeout=1.0)]

            assert asyncio.run(_drain_kv_events()) == []

            kv_cap = proxy.get_kv_cache_capacity()
            assert kv_cap == {
                "maxNumBlocks": 64,
                "tokensPerBlock": 32,
                "maxNumTokens": 2048,
            }
            with pytest.raises(EngineUnsupportedError):
                proxy.start_profile()
            with pytest.raises(EngineUnsupportedError):
                proxy.stop_profile()

            # 7. Proxy shutdown unblocks pending requests with EngineDeadError (no hang)
            res_pending = proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[25, 21],
                    sampling_params=SamplingParams(
                        max_tokens=8, temperature=0.0, end_id=2, pad_id=0
                    ),
                    streaming=True,
                )
            )
            proxy.shutdown()
            assert proxy.check_health() is False
            with pytest.raises(EngineDeadError):
                res_pending.result(timeout=5.0)
            # Subsequent submit fails fast with EngineDeadError.
            with pytest.raises(EngineDeadError):
                proxy.submit(
                    GenerationRequest(
                        prompt_token_ids=[21],
                        sampling_params=SamplingParams(max_tokens=2, end_id=2, pad_id=0),
                    )
                )
        finally:
            proxy.shutdown()
            proxy.shutdown()  # Idempotent


def test_grpc_proxy_engine_exit_unblocks_pending_request(tmp_path: Path) -> None:
    """When the external engine process terminates mid-request, GenerationResult fails fast."""
    from tensorrt_llm.executor import GenerationRequest, RequestError
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
    from tensorrt_llm.sampling_params import SamplingParams

    tok = _SimpleChatTokenizer()
    script_path = tmp_path / "external_custom_engine_kill.py"
    port_file = tmp_path / "engine_kill.port"
    state_file = tmp_path / "engine_kill.state.json"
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
    proxy: GenerationExecutorGrpcProxy | None = None
    try:
        deadline = time.monotonic() + 20.0
        endpoint = ""
        while time.monotonic() < deadline:
            assert proc.poll() is None
            if port_file.exists() and port_file.read_text(encoding="utf-8").strip():
                endpoint = f"127.0.0.1:{int(port_file.read_text(encoding='utf-8').strip())}"
                break
            time.sleep(0.05)
        assert endpoint

        proxy = GenerationExecutorGrpcProxy(
            endpoint,
            tokenizer=tok,
            is_llm_executor=True,
            ready_timeout=15.0,
            control_timeout=2.0,
            engine_lost_timeout=1.0,
            health_poll_interval=0.2,
            check_tokenizer_fingerprint=False,
            start_health_watcher=True,
        )
        res = proxy.submit(
            GenerationRequest(
                prompt_token_ids=[25, 21],
                sampling_params=SamplingParams(max_tokens=8, temperature=0.0, end_id=2, pad_id=0),
                streaming=True,
            )
        )
        res._result_step(timeout=10.0)
        assert res.outputs[0].token_ids

        # Terminate external engine while request is still streaming.
        proc.terminate()
        proc.wait(timeout=5.0)

        with pytest.raises((RequestError, RuntimeError)):
            res.result(timeout=10.0)
    finally:
        if proxy is not None:
            proxy.shutdown()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError, ValueError):
                    stream.close()


@pytest.mark.parametrize("request_mode", ["batch", "async", "preprocessed"])
def test_llm_construction_via_env_endpoint_on_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request_mode: str
) -> None:
    """LLM() with TLLM_ENGINE_ENDPOINT connects via GenerationExecutorGrpcProxy on CPU."""
    from tensorrt_llm.llmapi import LLM
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
    from tensorrt_llm.llmapi.llm import RequestOutput
    from tensorrt_llm.llmapi.tokenizer import TokenizerBase
    from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams

    class _WrappedChatTokenizer(TokenizerBase):
        def __init__(self) -> None:
            self._inner = _SimpleChatTokenizer()

        @property
        def eos_token_id(self) -> int:
            return self._inner.eos_token_id

        @property
        def pad_token_id(self) -> int:
            return self._inner.pad_token_id

        @property
        def tokenizer(self) -> _SimpleChatTokenizer:
            return self._inner

        def encode(
            self,
            text: str,
            add_special_tokens: bool = True,
            **kwargs: object,
        ) -> list[int]:
            return self._inner.encode(text, add_special_tokens=add_special_tokens, **kwargs)

        def decode(
            self,
            token_ids: list[int],
            skip_special_tokens: bool = True,
            **kwargs: object,
        ) -> str:
            return self._inner.decode(token_ids, skip_special_tokens=skip_special_tokens, **kwargs)

        def batch_encode_plus(
            self, texts: list[str], **kwargs: object
        ) -> dict[str, list[list[int]]]:
            return {"input_ids": [self.encode(t, **kwargs) for t in texts]}

        def __len__(self) -> int:
            return len(self._inner)

    model_dir = tmp_path / "custom_arch_model"
    model_dir.mkdir()
    # Use a known HF model_type so AutoConfig parses config.json into a non-None
    # PretrainedConfig, while giving an unregistered architectures entry + NVFP4
    # quant config so constructing LLM() proves llm.py skips both
    # check_quantization_compute_capability and check_architecture_registered.
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["UnregisteredCustomEngineForCausalLM"],
                "model_type": "llama",
                "vocab_size": 32,
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "intermediate_size": 64,
                "eos_token_id": 2,
                "bos_token_id": 1,
                "pad_token_id": 0,
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "producer": {"name": "modelopt", "version": "0.1.0"},
                "quantization": {"quant_algo": "NVFP4"},
            }
        ),
        encoding="utf-8",
    )

    with _spawn_external_custom_engine(tmp_path, support_json_schema=True) as (
        endpoint,
        state_file,
    ):
        monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", endpoint)
        monkeypatch.setenv("TLLM_ENGINE_READY_TIMEOUT", "15")
        monkeypatch.setenv("TLLM_ENGINE_CONTROL_TIMEOUT", "5")
        # Simulate a CPU-only frontend host: neither get_sm_version nor
        # torch.cuda.device_count may be needed when constructing a remote LLM.
        monkeypatch.setattr("tensorrt_llm.executor.startup_checks.get_sm_version", lambda: 80)
        cuda_probe_calls: list[int] = []

        def _forbid_cuda_device_count() -> int:
            cuda_probe_calls.append(1)
            raise AssertionError("remote engine frontend must not probe torch.cuda.device_count")

        monkeypatch.setattr("torch.cuda.device_count", _forbid_cuda_device_count)
        llm = LLM(
            model=str(model_dir),
            tokenizer=_WrappedChatTokenizer(),
            tensor_parallel_size=2,
            return_perf_metrics=True,
        )
        try:
            assert cuda_probe_calls == []
            assert llm._hf_model_config is not None
            assert llm._hf_model_config.architectures == ["UnregisteredCustomEngineForCausalLM"]
            assert isinstance(llm._executor, GenerationExecutorGrpcProxy)
            assert llm._check_health() is True
            output = llm.generate(
                "hi",
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0, end_id=2, pad_id=0),
                use_tqdm=False,
            )
            assert output.outputs[0].text == "Hello world"
            assert output.outputs[0].finish_reason == "stop"
            assert llm.args.guided_decoding_backend is None

            def generate_guided(params: SamplingParams) -> list[RequestOutput]:
                if request_mode == "batch":
                    return llm.generate(
                        ["hi", "hi"], sampling_params=[params, params], use_tqdm=False
                    )
                inputs = (
                    llm.preprocess("hi", sampling_params=params)
                    if request_mode == "preprocessed"
                    else "hi"
                )
                return [llm.generate_async(inputs, sampling_params=params).result(timeout=10.0)]

            schema = {"type": "object", "properties": {"value": {"type": "string"}}}
            guided_params = SamplingParams(
                max_tokens=4,
                temperature=0.0,
                end_id=2,
                pad_id=0,
                guided_decoding=GuidedDecodingParams(json=schema),
            )
            for guided_output in generate_guided(guided_params):
                assert guided_output.outputs[0].text == "Hello world"
                assert guided_output.outputs[0].finish_reason == "stop"
            state = json.loads(state_file.read_text(encoding="utf-8"))
            expected_count = 2 if request_mode == "batch" else 1
            assert state["guided_schemas"][0] is None
            assert [json.loads(value) for value in state["guided_schemas"][1:]] == [
                schema
            ] * expected_count

            unsupported_params = SamplingParams(
                max_tokens=4,
                temperature=0.0,
                end_id=2,
                pad_id=0,
                guided_decoding=GuidedDecodingParams(json_object=True),
            )
            with pytest.raises(
                ValueError, match=r"guided_decoding guided\.json_object is not supported"
            ):
                generate_guided(unsupported_params)
            assert (
                json.loads(state_file.read_text(encoding="utf-8"))["submitted_handles"]
                == state["submitted_handles"]
            )
        finally:
            llm.shutdown()


def test_llm_rejects_malformed_env_endpoint_before_downloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """LLM() validates TLLM_ENGINE_ENDPOINT before any tokenizer or model download."""
    from tensorrt_llm.llmapi import LLM
    from tensorrt_llm.llmapi import utils as llmapi_utils

    downloads: list[str] = []

    def _record_download(spec: str, **kwargs: object) -> Path:
        downloads.append(spec)
        return tmp_path / "missing"

    monkeypatch.setattr(llmapi_utils, "download_hf_partial", _record_download)
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "bad host:1")
    with pytest.raises(ValueError, match="TLLM_ENGINE_ENDPOINT"):
        LLM(model=str(tmp_path), tokenizer="org/remote-tokenizer")
    assert downloads == []

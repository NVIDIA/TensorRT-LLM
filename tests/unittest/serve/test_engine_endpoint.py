# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for trtllm-serve TLLM_ENGINE_ENDPOINT env routing and external custom-engine ASGI E2E."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from click.testing import CliRunner
from fastapi import Request
from test_common.serve.app_factory import AggConfig, ServeTestEnv, isolated_serve_env
from test_common.serve.fakes import FakeLLM, ScriptedOutput, ScriptedRequestOutput

import tensorrt_llm
from tensorrt_llm.commands import serve as serve_mod
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.inputs.media_io import BaseMediaIO
from tensorrt_llm.llmapi import LLM
from tensorrt_llm.llmapi.engine_client.grpc import errors as errors_mod
from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
from tensorrt_llm.llmapi.llm import RequestOutput
from tensorrt_llm.llmapi.llm_args import MemoryMonitorConfig
from tensorrt_llm.llmapi.tokenizer import TokenizerBase
from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams
from tensorrt_llm.serve import openai_server as openai_server_mod
from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("openengine", "option", "use_override"),
    [
        (False, "kv_connector_config", False),
        (True, "kv_connector_config", False),
        (False, "enable_kv_cache_events", False),
        (False, "enable_kv_cache_events", True),
        (True, "enable_kv_cache_events", False),
        (True, "enable_kv_cache_events", True),
    ],
)
def test_remote_frontend_rejects_local_kv_config_before_launch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    openengine: bool,
    option: str,
    use_override: bool,
) -> None:
    """Reject engine-only settings before either frontend can wait for a connection."""
    config = tmp_path / "frontend.yaml"
    args = [str(tmp_path), "--config", str(config)]
    launch = Mock()
    monkeypatch.setattr(serve_mod, "get_is_diffusion_only_model", lambda _model: False)
    if openengine:
        from tensorrt_llm.grpc.openengine import server as oe_server

        monkeypatch.setattr(oe_server, "launch_server", launch)
        args.extend(["--grpc", "--grpc-protocol", "openengine"])
    else:
        monkeypatch.setattr(serve_mod, "launch_server", launch)
    if option == "kv_connector_config":
        config.write_text("kv_connector_config: {connector: mooncake-store}\n", encoding="utf-8")
    else:
        config.write_text(
            "kv_cache_config:\n  kv_events_config:\n    enable_kv_cache_events: true\n",
            encoding="utf-8",
        )
        if use_override:
            # A nested override turns the validated KvCacheConfig back into a mapping.
            args.extend(["--set", "kv_cache_config.kv_events_config.hwm=100"])
    result = CliRunner().invoke(
        serve_mod.serve, args, env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"}
    )
    assert result.exit_code == 2, result.exception or result.output
    assert "TLLM_ENGINE_ENDPOINT does not support" in result.output
    assert option in result.output
    launch.assert_not_called()


def test_remote_http_frontend_allows_disagg_cli_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Allow HTTP remote disagg CLI options (--server_role, auth key, cluster) and gate gen role."""
    from tensorrt_llm.llmapi.disagg_utils import ServerRole

    captured: dict[str, object] = {}

    def _fake_launch(**kwargs: object) -> None:
        captured.clear()
        captured.update(kwargs)

    monkeypatch.setattr(serve_mod, "launch_server", _fake_launch)
    monkeypatch.setattr(serve_mod, "get_is_diffusion_only_model", lambda _model: False)
    runner = CliRunner()

    # --server_role CONTEXT + --disagg_cluster_uri + internal_request_auth_key succeeds.
    auth_cfg = tmp_path / "auth.yaml"
    auth_cfg.write_text("internal_request_auth_key: test-shared-secret\n", encoding="utf-8")
    res_ctx = runner.invoke(
        serve_mod.serve,
        [
            str(tmp_path),
            "--server_role",
            "context",
            "--disagg_cluster_uri",
            "http://127.0.0.1:9000",
            "--config",
            str(auth_cfg),
        ],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_ctx.exit_code == 0, res_ctx.exception or res_ctx.output
    assert captured["server_role"] == ServerRole.CONTEXT
    assert captured["internal_disagg_auth_key"] == "test-shared-secret"
    assert captured["disagg_cluster_config"] is not None

    # --server_role GENERATION with internal_request_auth_key succeeds.
    res_gen_ok = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--server_role", "generation", "--config", str(auth_cfg)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_gen_ok.exit_code == 0, res_gen_ok.exception or res_gen_ok.output
    assert captured["server_role"] == ServerRole.GENERATION
    assert captured["internal_disagg_auth_key"] == "test-shared-secret"

    # --server_role GENERATION without internal_request_auth_key fails fast at startup.
    res_gen_no_key = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--server_role", "generation"],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_gen_no_key.exit_code == 2
    assert "internal_request_auth_key" in res_gen_no_key.output
    assert "--server_role" in res_gen_no_key.output

    # Environment or YAML env_overrides generation role without key fails fast too;
    # YAML env_overrides TRTLLM_DISAGG_BENCHMARK_GEN_ONLY=1 exempts it.
    res_env_gen = runner.invoke(
        serve_mod.serve,
        [str(tmp_path)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051", "TRTLLM_DISAGG_ROLE": "gen0"},
    )
    assert res_env_gen.exit_code == 2
    assert "internal_request_auth_key" in res_env_gen.output
    assert "TRTLLM_DISAGG_ROLE" in res_env_gen.output

    ov_gen_cfg = tmp_path / "ov_gen.yaml"
    ov_gen_cfg.write_text("env_overrides:\n  TRTLLM_DISAGG_ROLE: generation\n", encoding="utf-8")
    res_ov_gen = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(ov_gen_cfg)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_ov_gen.exit_code == 2
    assert "env_overrides.TRTLLM_DISAGG_ROLE" in res_ov_gen.output

    ov_bench_cfg = tmp_path / "ov_bench.yaml"
    ov_bench_cfg.write_text(
        "env_overrides:\n  TRTLLM_DISAGG_ROLE: generation\n"
        "  TRTLLM_DISAGG_BENCHMARK_GEN_ONLY: '1'\n",
        encoding="utf-8",
    )
    res_ov_bench = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(ov_bench_cfg)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_ov_bench.exit_code == 0, res_ov_bench.exception or res_ov_bench.output

    # --disagg_cluster_uri without --server_role fails fast.
    res_no_role = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--disagg_cluster_uri", "http://127.0.0.1:9000"],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_no_role.exit_code == 2
    assert "--server_role" in res_no_role.output

    # Unsupported role (mm_encoder) and local cache_transceiver_config are still rejected.
    res_mm = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--server_role", "mm_encoder"],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_mm.exit_code == 2
    assert "--server_role" in res_mm.output

    xt_cfg = tmp_path / "cache_transceiver.yaml"
    xt_cfg.write_text("cache_transceiver_config:\n  backend: DEFAULT\n", encoding="utf-8")
    res_xt = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--server_role", "context", "--config", str(xt_cfg)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_xt.exit_code == 2
    assert "cache_transceiver_config" in res_xt.output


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
        [str(tmp_path), "--server_role", "mm_encoder"],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_role.exit_code != 0
    assert "--server_role" in res_role.output

    # Valid env var dispatches to launch_server with single-frontend llm_args.
    captured: dict[str, object] = {}

    def _fake_launch(**kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(serve_mod, "launch_server", _fake_launch)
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
    llm_args_quoted = captured["llm_args"]
    assert isinstance(llm_args_quoted, dict)
    assert llm_args_quoted["num_serve_frontends"] == 1
    assert llm_args_quoted["num_postprocess_workers"] == 0
    assert llm_args_quoted["max_beam_width"] == 1

    # Multi-frontend (>1) and postprocess workers (>0) are accepted for TLLM_ENGINE_ENDPOINT,
    # while non-positive frontend counts or negative postproc counts are rejected cleanly.
    multi_yaml = tmp_path / "multi_ok.yaml"
    multi_yaml.write_text(
        "num_serve_frontends: 4\nnum_postprocess_workers: 2\n",
        encoding="utf-8",
    )
    captured.clear()
    res_multi_ok = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(multi_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_multi_ok.exit_code == 0, res_multi_ok.output
    llm_args_multi = captured["llm_args"]
    assert isinstance(llm_args_multi, dict)
    assert llm_args_multi["num_serve_frontends"] == 4
    assert llm_args_multi["num_postprocess_workers"] == 2

    bad_fe_yaml = tmp_path / "bad_fe.yaml"
    bad_fe_yaml.write_text("num_serve_frontends: 0\n", encoding="utf-8")
    res_bad_fe = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(bad_fe_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_bad_fe.exit_code != 0
    assert "num_serve_frontends >= 1" in res_bad_fe.output

    bad_pp_neg_yaml = tmp_path / "bad_pp_neg.yaml"
    bad_pp_neg_yaml.write_text("num_postprocess_workers: -1\n", encoding="utf-8")
    res_bad_pp_neg = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(bad_pp_neg_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_bad_pp_neg.exit_code != 0
    assert "non-negative num_postprocess_workers" in res_bad_pp_neg.output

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

    bad_lora_yaml = tmp_path / "lora.yaml"
    bad_lora_yaml.write_text("lora_config:\n  lora_dir: []\n", encoding="utf-8")
    res_bad_lora = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(bad_lora_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_bad_lora.exit_code != 0
    assert "TLLM_ENGINE_ENDPOINT does not support LoRA" in res_bad_lora.output

    bad_enable_lora_yaml = tmp_path / "enable_lora.yaml"
    bad_enable_lora_yaml.write_text("enable_lora: true\n", encoding="utf-8")
    res_bad_enable_lora = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(bad_enable_lora_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_bad_enable_lora.exit_code != 0
    assert "TLLM_ENGINE_ENDPOINT does not support LoRA" in res_bad_enable_lora.output

    bad_skip_tok_yaml = tmp_path / "skip_tok.yaml"
    bad_skip_tok_yaml.write_text("skip_tokenizer_init: true\n", encoding="utf-8")
    res_bad_skip_tok = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(bad_skip_tok_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_bad_skip_tok.exit_code != 0
    assert "TLLM_ENGINE_ENDPOINT requires tokenizer" in res_bad_skip_tok.output

    # YAML env_overrides must not redirect TLLM_ENGINE_ENDPOINT or timeouts on the HTTP path.
    override_ep_yaml = tmp_path / "override_ep.yaml"
    override_ep_yaml.write_text(
        "env_overrides:\n  TLLM_ENGINE_ENDPOINT: '127.0.0.1:50052'\n", encoding="utf-8"
    )
    res_override_diff = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(override_ep_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_override_diff.exit_code != 0
    assert "does not allow env_overrides to change it" in res_override_diff.output

    res_override_only = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(override_ep_yaml)],
        env={},
    )
    assert res_override_only.exit_code != 0
    assert "does not allow env_overrides to change it" in res_override_only.output

    override_timeout_yaml = tmp_path / "override_timeout.yaml"
    override_timeout_yaml.write_text(
        "env_overrides:\n  TLLM_ENGINE_CONTROL_TIMEOUT: '99'\n", encoding="utf-8"
    )
    res_override_timeout = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(override_timeout_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051", "TLLM_ENGINE_CONTROL_TIMEOUT": "5"},
    )
    assert res_override_timeout.exit_code != 0
    assert "TLLM_ENGINE_CONTROL_TIMEOUT" in res_override_timeout.output
    assert "does not allow env_overrides to change it" in res_override_timeout.output

    # Empty timeout override when process timeout is unset, or timeout override without endpoint.
    empty_timeout_yaml = tmp_path / "empty_timeout.yaml"
    empty_timeout_yaml.write_text(
        "env_overrides:\n  TLLM_ENGINE_CONTROL_TIMEOUT: ''\n", encoding="utf-8"
    )
    res_empty_timeout = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(empty_timeout_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert res_empty_timeout.exit_code != 0
    assert "TLLM_ENGINE_CONTROL_TIMEOUT" in res_empty_timeout.output

    res_timeout_no_ep = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(override_timeout_yaml)],
        env={},
    )
    assert res_timeout_no_ep.exit_code != 0
    assert "TLLM_ENGINE_CONTROL_TIMEOUT" in res_timeout_no_ep.output

    captured.clear()
    same_override_yaml = tmp_path / "same_override.yaml"
    same_override_yaml.write_text(
        "env_overrides:\n  TLLM_ENGINE_ENDPOINT: '127.0.0.1:50051'\n"
        "  TLLM_ENGINE_CONTROL_TIMEOUT: 5\n",
        encoding="utf-8",
    )
    res_same_override = runner.invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(same_override_yaml)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051", "TLLM_ENGINE_CONTROL_TIMEOUT": "5.0"},
    )
    assert res_same_override.exit_code == 0, res_same_override.output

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
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8123
    llm_args_ok = captured["llm_args"]
    assert isinstance(llm_args_ok, dict)
    assert llm_args_ok["num_serve_frontends"] == 1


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
    support_json_schema = sys.argv[6] == "1"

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
        "prompt_logprobs_requested": [],
        "has_conversation_id": [],
    }

    def _atomic_write_text(path: Path, text: str) -> None:
        tmp_path = path.with_name(f"{path.name}.tmp")
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)

    def _flush_state() -> None:
        _atomic_write_text(state_file, json.dumps(STATE))

    def _build_capabilities():
        caps = pb.capabilities_pb2.Capabilities(
            model=pb.capabilities_pb2.ModelCapabilities(
                engine_name="external-custom-engine",
                engine_build="0.1",
                vocab_size=32,
                max_seq_len=1024,
                max_num_tokens=64,
                chunked_prefill=False,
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
            tokenizer=pb.capabilities_pb2.TokenizerFingerprint(
                vocab_size=32,
                eos_token_ids=list(json.loads(sys.argv[5])) or [2],
                bos_token_id=1,
            ),
        )
        return caps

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
                want_lp = req.HasField("output") and req.output.HasField("logprobs")
                lp_k = int(req.output.logprobs) if want_lp else 0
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
                                lp_sampled=[-0.1] if want_lp else None,
                                lp_topk=[[(tid, -0.1)]] if (want_lp and lp_k > 0) else None,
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
                            STATE["has_conversation_id"].append(
                                req.sched.HasField("conversation_id")
                            )
                            STATE["logit_bias_counts"].append(
                                len(req.sampling.logit_bias) if req.HasField("sampling") else 0
                            )
                            STATE["guided_schemas"].append(
                                req.guided.json_schema if req.HasField("guided") else None
                            )
                            STATE["prompt_logprobs_requested"].append(
                                bool(
                                    req.HasField("output")
                                    and req.output.HasField("prompt_logprobs")
                                )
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
        token_ids: int | list[int],
        skip_special_tokens: bool = True,
        spaces_between_special_tokens: bool = True,
    ) -> str:
        del spaces_between_special_tokens
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        specials = {0, 1, 2}
        return "".join(
            self._id_to_tok.get(int(tid), f"<{tid}>")
            for tid in ids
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
    def bos_token_id(self) -> int:
        return self._inner.bos_token_id

    @property
    def vocab_size(self) -> int:
        return self._inner.vocab_size

    @property
    def chat_template(self) -> str:
        return self._inner.chat_template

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
        token_ids: int | list[int],
        skip_special_tokens: bool = True,
        **kwargs: object,
    ) -> str:
        return self._inner.decode(token_ids, skip_special_tokens=skip_special_tokens, **kwargs)

    def apply_chat_template(
        self,
        conversation: list[dict[str, object]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: object,
    ) -> str | list[int]:
        return self._inner.apply_chat_template(
            conversation,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )

    def batch_encode_plus(self, texts: list[str], **kwargs: object) -> dict[str, list[list[int]]]:
        return {"input_ids": [self.encode(t, **kwargs) for t in texts]}

    def __len__(self) -> int:
        return len(self._inner)


def _make_minimal_model_dir(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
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
    return model_dir


@contextmanager
def _spawn_external_custom_engine_proc(
    tmp_path: Path,
    *,
    name_prefix: str = "engine",
    tokenizer_eos: tuple[int, ...] = (),
    support_json_schema: bool = False,
) -> Iterator[tuple[str, Path, subprocess.Popen[str]]]:
    script_path = tmp_path / f"external_custom_{name_prefix}.py"
    port_file = tmp_path / f"{name_prefix}.port"
    state_file = tmp_path / f"{name_prefix}.state.json"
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
            json.dumps(tokenizer_eos),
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
                yield f"127.0.0.1:{port}", state_file, proc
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


@contextmanager
def _spawn_external_custom_engine(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    with _spawn_external_custom_engine_proc(tmp_path) as (endpoint, state_file, _proc):
        yield endpoint, state_file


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
    """Attach LLM + OpenAIServer over GenerationExecutorGrpcProxy to a standalone custom engine."""
    OpenAIServer = openai_server_mod.OpenAIServer

    runtime_control_key = "test-runtime-control-secret-key"
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", runtime_control_key)

    model_dir = _make_minimal_model_dir(tmp_path / "e2e_model")

    with _spawn_external_custom_engine(tmp_path) as (endpoint, state_file):
        monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", endpoint)
        monkeypatch.setenv("TLLM_ENGINE_READY_TIMEOUT", "15")
        monkeypatch.setenv("TLLM_ENGINE_CONTROL_TIMEOUT", "10")
        tok = _WrappedChatTokenizer()
        llm = LLM(
            model=str(model_dir),
            tokenizer=tok,
            memory_monitor_config=MemoryMonitorConfig(mode="full"),
        )
        assert isinstance(llm._executor, GenerationExecutorGrpcProxy)
        proxy = llm._executor
        server = OpenAIServer(
            generator=llm,
            model="external-custom-engine-v1",
            tool_parser=None,
            server_role=None,
            metadata_server_cfg=None,
            chat_template=tok.chat_template,
        )

        async def _run_e2e() -> None:
            try:
                assert proxy.is_external_grpc_engine is True
                assert server._is_external_grpc_engine() is True

                # Verify unsupported routes keep clean native OpenAPI schemas.
                openapi_paths = server.app.openapi().get("paths", {})
                for route_path, method_key in (
                    ("/start_profile", "post"),
                    ("/stop_profile", "post"),
                    ("/memory_report", "get"),
                ):
                    op = openapi_paths.get(route_path, {}).get(method_key, {})
                    param_names = {p.get("name") for p in op.get("parameters", [])}
                    assert "_msg" not in param_names, (route_path, param_names)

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

                    # 2. Non-streaming /v1/completions (with and without logit_bias)
                    r_comp = await client.post(
                        "/v1/completions",
                        json={
                            "model": "external-custom-engine-v1",
                            "prompt": "Hello",
                            "max_tokens": 3,
                            "temperature": 0.0,
                            "logit_bias": {"10": 1.5},
                        },
                    )
                    assert r_comp.status_code == 200, r_comp.text
                    assert r_comp.json()["choices"][0]["text"] == "Hello world"
                    state_after_comp = json.loads(state_file.read_text(encoding="utf-8"))
                    assert state_after_comp["logit_bias_counts"][-1] == 1

                    # 2b. Echo /v1/completions with logprobs skips prompt_logprobs on external engine
                    r_echo = await client.post(
                        "/v1/completions",
                        json={
                            "model": "external-custom-engine-v1",
                            "prompt": "Hello",
                            "echo": True,
                            "logprobs": 1,
                            "max_tokens": 3,
                            "temperature": 0.0,
                        },
                    )
                    assert r_echo.status_code == 200, r_echo.text
                    assert r_echo.json()["choices"][0]["text"] == "HelloHello world"
                    state_after_echo = json.loads(state_file.read_text(encoding="utf-8"))
                    assert state_after_echo["prompt_logprobs_requested"][-1] is False

                    # This engine does not advertise sched.conversation_id.
                    r_chat = await client.post(
                        "/v1/chat/completions",
                        headers={"X-Session-ID": "sess-1"},
                        json={
                            "model": "external-custom-engine-v1",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 3,
                            "temperature": 0.0,
                        },
                    )
                    assert r_chat.status_code == 200, r_chat.text
                    assert r_chat.json()["choices"][0]["message"]["content"] == "Hello world"
                    state_after_chat = json.loads(state_file.read_text(encoding="utf-8"))
                    assert state_after_chat["has_conversation_id"][-1] is False

                    # Exceed only the prefill limit. Its message does not match the
                    # legacy context-length pattern, so this requires the engine error code.
                    for stream in (False, True):
                        too_long = await client.post(
                            "/v1/chat/completions",
                            json={
                                "model": "external-custom-engine-v1",
                                "messages": [{"role": "user", "content": "hi"}],
                                "prompt_token_ids": [21] * 65,
                                "max_tokens": 1,
                                "stream": stream,
                            },
                        )
                        assert too_long.status_code == 400, too_long.text
                        assert "without chunked_prefill" in too_long.json()["message"]
                        assert too_long.json()["code"] == "context_length_exceeded"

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
                    req_out = llm.generate_async(
                        {"prompt_token_ids": [25, 21]},
                        sampling_params=SamplingParams(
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

                    # 7b. Unsupported control endpoints return HTTP 501; auth-protected routes keep auth dep
                    r_501 = await client.get("/v1/data_transceiver_state")
                    assert r_501.status_code == 501, (
                        "GET",
                        "/v1/data_transceiver_state",
                        r_501.status_code,
                        r_501.text,
                    )
                    for method, path in (
                        ("GET", "/memory_report"),
                        ("POST", "/start_profile"),
                        ("POST", "/stop_profile"),
                    ):
                        r_unauth = await client.request(method, path)
                        assert r_unauth.status_code == 401, (
                            method,
                            path,
                            r_unauth.status_code,
                            r_unauth.text,
                        )
                        auth_headers = build_runtime_control_auth_headers(
                            runtime_control_key, method, path, b""
                        )
                        r_auth = await client.request(method, path, headers=auth_headers)
                        assert r_auth.status_code == 501, (
                            method,
                            path,
                            r_auth.status_code,
                            r_auth.text,
                        )

                    # 8. /server_info reflects live session disconnected state and /health flips to 503
                    assert proxy._session is not None
                    proxy._run_coro_sync(proxy._session.close(cancel_inflight=True), timeout=5.0)
                    r_disc = await client.get("/server_info")
                    assert r_disc.status_code == 200
                    assert r_disc.json()["engine"]["connected"] is False
                    assert (await client.get("/health")).status_code == 503
            finally:
                try:
                    llm.shutdown()
                finally:
                    _teardown_openai_server(server)

        asyncio.run(_run_e2e())


@pytest.mark.parametrize("model_type", ["llama", "gpt_oss"])
def test_chat_validation_error_status(serve_env: ServeTestEnv, model_type: str) -> None:
    """Both chat handlers preserve engine status and ordinary ValueError semantics."""
    server = serve_env.build_openai_server(AggConfig(model_type=model_type))
    assert server.use_harmony == (model_type == "gpt_oss")
    if server.use_harmony:
        adapter = Mock(spec=openai_server_mod.HarmonyAdapter)
        adapter.get_stop_tokens.return_value = [1]
        server.harmony_adapter = adapter

    generator = server.generator
    assert isinstance(generator, FakeLLM)
    client = serve_env.client(server.app, lifespan=False)
    body = {
        "model": "fake-model",
        "messages": [{"role": "user", "content": "hi"}],
        "prompt_token_ids": [5],
    }
    conflict = errors_mod.EngineValidationError(
        "duplicate", code=pb.common_pb2.ERROR_CODE_ALREADY_EXISTS
    )
    generator.script(
        ScriptedOutput(raise_on_call=conflict),
        ScriptedOutput(raise_on_call=ValueError("invalid input")),
    )
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 409, response.text
    assert response.json()["type"] == "ConflictError"
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 400, response.text
    assert response.json()["type"] == "BadRequestError"
    assert response.json()["message"] == "invalid input"


def test_completion_aborts_submitted_prompts(
    serve_env: ServeTestEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rejecting a later prompt aborts earlier requests and stops their disconnect checks."""
    server = serve_env.build_openai_server(AggConfig())
    generator = server.generator
    assert isinstance(generator, FakeLLM)
    rejection = errors_mod.EngineValidationError(
        "too long", code=pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG
    )
    generator.script(ScriptedOutput(), ScriptedOutput(), ScriptedOutput(raise_on_call=rejection))
    watchers: list[asyncio.Task[object]] = []

    async def _watch(_request: Request, _promise: ScriptedRequestOutput) -> None:
        task = asyncio.current_task()
        assert task is not None
        watchers.append(task)
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "await_disconnected", _watch)

    async def _run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://testserver"
        ) as client:
            response = await client.post(
                "/v1/completions",
                json={"model": "fake-model", "prompt": ["ok1", "ok2", "too_long"]},
            )
            assert response.status_code == 400, response.text
            assert response.json()["code"] == "context_length_exceeded"
            first, second, rejected = generator.generate_calls
            assert rejected.result is None
            for call in (first, second):
                assert call.result is not None and call.result.aborted()
            assert len(watchers) == 2
            await asyncio.wait(watchers, timeout=2.0)
            assert all(task.cancelled() for task in watchers)

    asyncio.run(_run())


def test_public_error_policy_basics() -> None:
    """Public-error policy replaces remote engine text while preserving allowlisted fields."""
    internal_err = errors_mod.error_info_to_exception(
        pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_INTERNAL,
            message="failed to open /run/trtllm/engine.sock at 10.20.30.40:50051 and [::1]:8000",
            field="route[10.20.30.40:50051]",
        ),
        target="unix:///run/trtllm/engine.sock",
    )
    assert "/run/trtllm/engine.sock" not in str(internal_err)
    assert "10.20.30.40:50051" not in str(internal_err)
    assert "[::1]:8000" not in str(internal_err)
    assert internal_err.field is None
    assert internal_err.engine_message == errors_mod.error_code_to_public_message(
        pb.common_pb2.ERROR_CODE_INTERNAL
    )
    client_err = errors_mod.error_info_to_exception(
        pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_UNSUPPORTED,
            message="sampling.top_k is not supported on 10.20.30.40:50051",
            field="sampling.top_k",
        ),
        target="dns:///sampling:50051",
    )
    assert client_err.field == "sampling.top_k"
    assert client_err.engine_message == errors_mod.error_code_to_public_message(
        pb.common_pb2.ERROR_CODE_UNSUPPORTED
    )
    assert "10.20.30.40" not in str(client_err)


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
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import LocalTokenizerFingerprint
    from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineUnsupportedError
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
    from tensorrt_llm.llmapi.llm import RequestOutput
    from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams

    tok = _SimpleChatTokenizer()

    compute_fp = GenerationExecutorGrpcProxy._compute_local_tokenizer_fingerprint
    checked_threads: list[bool] = []

    def _check_thread(
        client: GenerationExecutorGrpcProxy,
    ) -> LocalTokenizerFingerprint | None:
        from threading import current_thread

        assert current_thread() is not client._thread
        checked_threads.append(True)
        return compute_fp(client)

    monkeypatch.setattr(
        GenerationExecutorGrpcProxy, "_compute_local_tokenizer_fingerprint", _check_thread
    )
    with _spawn_external_custom_engine(tmp_path) as (endpoint, state_file):
        # Verify GenerationExecutor.create() dispatches on TLLM_ENGINE_ENDPOINT and supports
        # FrontendPostprocPool when num_postprocess_workers > 0.
        monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", endpoint)
        created_pp = GenerationExecutor.create(
            tokenizer=tok,
            postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=1),
            is_llm_executor=True,
        )
        assert isinstance(created_pp, GenerationExecutorGrpcProxy)
        assert created_pp.enable_postprocess_parallel is True
        created_pp.shutdown()

        created = GenerationExecutor.create(
            tokenizer=tok,
            is_llm_executor=True,
        )
        assert isinstance(created, GenerationExecutorGrpcProxy)
        assert checked_threads == [True, True]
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
    from tensorrt_llm.executor import GenerationRequest

    tok = _SimpleChatTokenizer()
    proxy: GenerationExecutorGrpcProxy | None = None
    with _spawn_external_custom_engine_proc(tmp_path, name_prefix="engine_kill") as (
        endpoint,
        _state_file,
        proc,
    ):
        try:
            proxy = GenerationExecutorGrpcProxy(
                endpoint,
                tokenizer=tok,
                is_llm_executor=True,
                ready_timeout=15.0,
                control_timeout=2.0,
                engine_lost_timeout=1.0,
                health_poll_interval=0.2,
                check_tokenizer_fingerprint=False,
                # Disable the health watcher so session disconnect deterministically owns the
                # terminal EngineRequestError(ERROR_CODE_ENGINE_DEAD, http_status=503) path.
                start_health_watcher=False,
            )
            res = proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[25, 21],
                    sampling_params=SamplingParams(
                        max_tokens=8, temperature=0.0, end_id=2, pad_id=0
                    ),
                    streaming=True,
                )
            )
            res._result_step(timeout=10.0)
            assert res.outputs[0].token_ids

            # Terminate external engine while request is still streaming.
            proc.terminate()
            proc.wait(timeout=5.0)

            with pytest.raises(errors_mod.EngineRequestError) as exc_info:
                res.result(timeout=10.0)
            assert exc_info.value.http_status == 503
        finally:
            if proxy is not None:
                proxy.shutdown()


def test_llm_construction_via_env_endpoint_on_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Construct one CPU remote LLM and validate all three guided-admission entry modes."""
    # Verify _WrappedChatTokenizer + _make_minimal_model_dir are reused across tests
    model_dir = _make_minimal_model_dir(tmp_path / "custom_arch_model")
    # Give an unregistered architectures entry + NVFP4 quant config so constructing
    # LLM() proves llm.py skips both check_quantization_compute_capability and
    # check_architecture_registered.
    (model_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "producer": {"name": "modelopt", "version": "0.1.0"},
                "quantization": {"quant_algo": "NVFP4"},
            }
        ),
        encoding="utf-8",
    )

    # An unresolved tokenizer source leaves the loaded generation config as the only
    # local source of the second EOS in the engine fingerprint.
    monkeypatch.setattr(_SimpleChatTokenizer, "name_or_path", str(tmp_path / "missing_tokenizer"))
    (model_dir / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [2, 9]}), encoding="utf-8"
    )
    with _spawn_external_custom_engine_proc(
        tmp_path, tokenizer_eos=(2, 9), support_json_schema=True
    ) as (endpoint, state_file, _engine_process):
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
            assert not llm._executor._verify_tokenizer_files
            fingerprint = llm._executor.capabilities.capabilities.tokenizer
            assert list(fingerprint.eos_token_ids) == [2, 9]
            assert llm._check_health() is True
            output = llm.generate(
                "hi",
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0, end_id=2, pad_id=0),
                use_tqdm=False,
            )
            assert output.outputs[0].text == "Hello world"
            assert output.outputs[0].finish_reason == "stop"
            assert llm.args.guided_decoding_backend is None

            def generate_guided(params: SamplingParams, request_mode: str) -> list[RequestOutput]:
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
            assert json.loads(state_file.read_text(encoding="utf-8"))["guided_schemas"] == [None]
            for request_mode in ("batch", "async", "preprocessed"):
                previous_state = json.loads(state_file.read_text(encoding="utf-8"))
                guided_params = SamplingParams(
                    max_tokens=4,
                    temperature=0.0,
                    end_id=2,
                    pad_id=0,
                    guided_decoding=GuidedDecodingParams(json=schema),
                )
                for guided_output in generate_guided(guided_params, request_mode):
                    assert guided_output.outputs[0].text == "Hello world"
                    assert guided_output.outputs[0].finish_reason == "stop"
                state = json.loads(state_file.read_text(encoding="utf-8"))
                expected_count = 2 if request_mode == "batch" else 1
                previous_count = len(previous_state["guided_schemas"])
                assert state["guided_schemas"][:previous_count] == previous_state["guided_schemas"]
                assert [
                    json.loads(value) for value in state["guided_schemas"][previous_count:]
                ] == [schema] * expected_count
                assert len(state["submitted_handles"]) == (
                    len(previous_state["submitted_handles"]) + expected_count
                )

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
                    generate_guided(unsupported_params, request_mode)
                assert (
                    json.loads(state_file.read_text(encoding="utf-8"))["submitted_handles"]
                    == state["submitted_handles"]
                )
        finally:
            llm.shutdown()


@pytest.mark.parametrize(
    ("name", "process_value", "override_value"),
    [
        ("TLLM_ENGINE_ENDPOINT", "localhost:50051", "localhost:1234"),
        ("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", "0", "1"),
        ("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", None, "1"),
        ("TLLM_ENGINE_READY_TIMEOUT", None, "15"),
        ("TLLM_ENGINE_CONTROL_TIMEOUT", "5", "2"),
    ],
)
def test_llm_rejects_engine_overrides_before_mutating_env(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    process_value: str | None,
    override_value: str,
) -> None:
    """Reject a conflicting option before applying any part of the mapping."""
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "localhost:50051")
    monkeypatch.setenv("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", "0")
    if process_value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, process_value)
    monkeypatch.delenv("OTHER_SETTING", raising=False)
    before = os.getenv(name)
    with pytest.raises(ValueError, match=f"{name} .*env_overrides"):
        LLM(model="org/model", env_overrides={"OTHER_SETTING": "x", name: override_value})
    assert "OTHER_SETTING" not in os.environ
    assert os.getenv(name) == before


@pytest.mark.parametrize(
    ("name", "process_value", "override_value"),
    [
        ("TLLM_ENGINE_ENDPOINT", "localhost:50051", " localhost:50051 "),
        ("TLLM_ENGINE_READY_TIMEOUT", "15", "15.0"),
        ("TLLM_ENGINE_CONTROL_TIMEOUT", "5.0", "5"),
        ("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", "1", True),
        ("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", "false", "0"),
        ("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", None, "0"),
        ("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", None, "false"),
        ("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", None, False),
    ],
)
def test_llm_accepts_matching_engine_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    process_value: str | None,
    override_value: object,
) -> None:
    """Accept overrides that repeat the active process setting semantically."""
    from tensorrt_llm.llmapi.engine_client._endpoint_config import (
        ENGINE_SERVER_INFO_DEBUG_ENV,
        validate_engine_env_overrides,
    )

    connect = Mock(side_effect=RuntimeError("stop at connection"))
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "localhost:50051")
    if process_value is None:
        # Register an undo entry before deleting so LLM(env_overrides=...) does not leak into os.environ.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, process_value)
    monkeypatch.setattr(
        "tensorrt_llm.llmapi.utils.download_hf_partial", Mock(side_effect=OSError("offline"))
    )
    monkeypatch.setattr(
        "tensorrt_llm.llmapi.llm_args.tokenizer_factory", Mock(return_value=_WrappedChatTokenizer())
    )
    monkeypatch.setattr(
        "tensorrt_llm.llmapi.engine_client.grpc_proxy.GenerationExecutorGrpcProxy", connect
    )
    with pytest.raises(RuntimeError, match="stop at connection"):
        LLM(model=str(_make_minimal_model_dir(tmp_path)), env_overrides={name: override_value})
    assert connect.call_count == 1
    if name == ENGINE_SERVER_INFO_DEBUG_ENV and process_value is None:
        # Local-engine startup (no TLLM_ENGINE_ENDPOINT) must also accept a falsy debug override.
        validate_engine_env_overrides({name: override_value}, process_endpoint=None, environ={})


@pytest.mark.parametrize("simulate_missing_httpx", [True, False])
def test_llm_does_not_retry_failed_tokenizer_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    simulate_missing_httpx: bool,
) -> None:
    """The executor must use the in-memory fingerprint after a failed metadata lookup."""
    from huggingface_hub.errors import HfHubHTTPError

    class _FakeHubHTTPError(HfHubHTTPError):
        def __init__(self) -> None:
            Exception.__init__(self, "hub unavailable")

    if simulate_missing_httpx:
        monkeypatch.setitem(sys.modules, "httpx", None)
        download_exc: Exception = _FakeHubHTTPError()
    else:
        download_exc = httpx.ConnectError("transport offline")
    download = Mock(side_effect=download_exc)
    connect = Mock(side_effect=RuntimeError("stop at connection"))
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "localhost:50051")
    monkeypatch.setattr("tensorrt_llm.llmapi.utils.download_hf_partial", download)
    monkeypatch.setattr(
        "tensorrt_llm.llmapi.llm_args.tokenizer_factory", Mock(return_value=_WrappedChatTokenizer())
    )
    monkeypatch.setattr(
        "tensorrt_llm.llmapi.engine_client.grpc_proxy.GenerationExecutorGrpcProxy", connect
    )
    with pytest.raises(RuntimeError, match="stop at connection"):
        LLM(model=str(_make_minimal_model_dir(tmp_path)), tokenizer="org/separate")
    download.assert_called_once()
    assert download.call_args.args == ("org/separate",)
    connect.assert_called_once()
    assert connect.call_args.kwargs["tokenizer_dir"] is None
    assert connect.call_args.kwargs["verify_tokenizer_files"] is False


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


def test_external_engine_status_mapping_context_length_and_engine_lost_signal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """OpenAIServer maps engine exceptions natively and launch_server wires set_on_engine_lost."""
    import signal
    from http import HTTPStatus
    from types import SimpleNamespace

    from tensorrt_llm.contracts.engine.v1 import wire_codec
    from tensorrt_llm.executor import GenerationRequest, GenerationResult
    from tensorrt_llm.executor.utils import CONTEXT_LENGTH_EXCEEDED_CODE, EngineDeadError

    OpenAIServer = openai_server_mod.OpenAIServer
    model_dir = _make_minimal_model_dir(tmp_path / "status_model")

    with _spawn_external_custom_engine(tmp_path) as (endpoint, _state_file):
        monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", endpoint)
        monkeypatch.setenv("TLLM_ENGINE_READY_TIMEOUT", "15")
        monkeypatch.setenv("TLLM_ENGINE_CONTROL_TIMEOUT", "5")
        tok = _WrappedChatTokenizer()
        llm = LLM(model=str(model_dir), tokenizer=tok)
        server = OpenAIServer(
            generator=llm,
            model="external-custom-engine-v1",
            tool_parser=None,
            server_role=None,
            metadata_server_cfg=None,
            chat_template=tok.chat_template,
        )
        try:
            proxy = llm._executor
            assert isinstance(proxy, GenerationExecutorGrpcProxy)
            # Constructing OpenAIServer directly must not arm SIGINT on engine loss.
            assert proxy._on_engine_lost is None

            # Status mapping via _create_error_response_for_exception (without sys.exc_info).
            cases: list[tuple[Exception, HTTPStatus]] = [
                (errors_mod.EngineUnsupportedError("no"), HTTPStatus.NOT_IMPLEMENTED),
                (
                    errors_mod.EngineRequestError(pb.common_pb2.ERROR_CODE_OVERLOADED, "busy"),
                    HTTPStatus.SERVICE_UNAVAILABLE,
                ),
                (
                    errors_mod.EngineRequestError(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT, "bad"),
                    HTTPStatus.BAD_REQUEST,
                ),
                (errors_mod.EngineUnavailableError("down"), HTTPStatus.SERVICE_UNAVAILABLE),
                (EngineDeadError(RuntimeError("lost")), HTTPStatus.SERVICE_UNAVAILABLE),
                (errors_mod.EngineClientError("internal"), HTTPStatus.INTERNAL_SERVER_ERROR),
            ]
            for exc, expected_status in cases:
                resp = server._create_error_response_for_exception(exc)
                assert resp.status_code == expected_status, (type(exc), resp.status_code)

            # Non-template ERROR_CODE_CONTEXT_TOO_LONG still produces code="context_length_exceeded".
            ctx_exc = errors_mod.EngineRequestError(
                pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG, "input too long"
            )
            ctx_resp = server._create_error_response_for_exception(ctx_exc)
            assert ctx_resp.status_code == HTTPStatus.BAD_REQUEST
            assert json.loads(ctx_resp.body)["code"] == CONTEXT_LENGTH_EXCEEDED_CODE

            # Both frame-row errors and SubmitAck rejections normalize ERROR_CODE_CONTEXT_TOO_LONG.
            class _RejectedStream:
                def __init__(self, exc: BaseException) -> None:
                    self._exc = exc

                async def wait_accepted(self) -> None:
                    raise self._exc

            for idx, is_row_error in enumerate((True, False), start=9001):
                req = GenerationRequest(
                    prompt_token_ids=[10, 20, 30],
                    sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
                )
                req.set_id(idx)
                res = GenerationResult(
                    req,
                    background_error_handler=proxy._handle_background_error,
                    executor=proxy,
                )
                with proxy._results_lock:
                    proxy._results[idx] = res
                    proxy._client_to_handle[idx] = idx
                    proxy._handle_to_client[idx] = idx
                    proxy._client_session_gen[idx] = proxy._session_gen
                if is_row_error:
                    err_row = wire_codec.FrameRow(
                        handle=idx,
                        seq=0,
                        tokens=[],
                        finish=pb.common_pb2.FINISH_REASON_ERROR,
                        row_flags=(
                            wire_codec.ROW_FLAG_FIRST_ROW
                            | wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                        ),
                        extra=pb.output_pb2.RowExtra(
                            error=pb.common_pb2.ErrorInfo(
                                code=pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
                                message="input too long",
                            )
                        ),
                    )
                    proxy._on_frame_rows(1, [err_row])
                else:
                    fake_stream = _RejectedStream(
                        errors_mod.error_info_to_exception(
                            pb.common_pb2.ErrorInfo(
                                code=pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
                                message="raw secret 10.20.30.40:50051 input too long",
                            ),
                            target=proxy.endpoint,
                        )
                    )
                    asyncio.run(proxy._watch_stream_accepted(idx, fake_stream))
                with pytest.raises(errors_mod.EngineRequestError) as norm_exc:
                    res.result(timeout=5.0)
                assert norm_exc.value.code == pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG
                resp_norm = server._create_error_response_for_exception(norm_exc.value)
                assert resp_norm.status_code == HTTPStatus.BAD_REQUEST
                body_norm = json.loads(resp_norm.body)
                assert body_norm["code"] == CONTEXT_LENGTH_EXCEEDED_CODE
                assert "maximum context length" in body_norm["message"]
                assert "resulted in 3 tokens" in body_norm["message"]
                assert "10.20.30.40" not in body_norm["message"]
                assert (
                    errors_mod.error_code_to_public_message(
                        pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG
                    )
                    in body_norm["message"]
                )

            # Wire the launcher callback via set_on_engine_lost: SIGINT fires once,
            # launch_server closes llm if uvloop.run fails before lifespan (and preserves the
            # primary exception if llm.shutdown raises), and subsequent set_on_engine_lost()
            # calls after loss raise EngineDeadError atomically.
            signals_sent: list[int] = []
            monkeypatch.setattr(signal, "raise_signal", signals_sent.append)
            registered_cb: list[object] = []
            shutdown_calls: list[int] = []

            class _StopBeforeUvicorn(RuntimeError):
                pass

            def _fake_uvloop_run(coro: object) -> None:
                close_fn = getattr(coro, "close", None)
                if callable(close_fn):
                    close_fn()
                registered_cb.append(proxy._on_engine_lost)
                raise _StopBeforeUvicorn()

            with monkeypatch.context() as mp:
                mp.setattr(llm, "shutdown", lambda: shutdown_calls.append(1))
                mp.setattr(serve_mod, "PyTorchLLM", lambda **kwargs: llm)
                mp.setattr(serve_mod, "OpenAIServer", lambda **kwargs: server)
                mp.setattr(serve_mod.uvloop, "run", _fake_uvloop_run)
                with pytest.raises(_StopBeforeUvicorn):
                    serve_mod.launch_server(
                        "127.0.0.1",
                        0,
                        {"model": str(model_dir), "backend": "pytorch"},
                        report_addr=str(tmp_path / "addr"),
                    )
            assert len(registered_cb) == 1 and callable(registered_cb[0])
            assert shutdown_calls == [1]

            # If llm.shutdown() raises during cleanup of an active failure, the primary
            # exception is preserved rather than masked.
            def _failing_shutdown() -> None:
                shutdown_calls.append(2)
                raise RuntimeError("shutdown boom")

            with monkeypatch.context() as mp:
                mp.setattr(llm, "shutdown", _failing_shutdown)
                mp.setattr(serve_mod, "PyTorchLLM", lambda **kwargs: llm)
                mp.setattr(serve_mod, "OpenAIServer", lambda **kwargs: server)
                mp.setattr(serve_mod.uvloop, "run", _fake_uvloop_run)
                with pytest.raises(_StopBeforeUvicorn):
                    serve_mod.launch_server(
                        "127.0.0.1",
                        0,
                        {"model": str(model_dir), "backend": "pytorch"},
                        report_addr=str(tmp_path / "addr2"),
                    )
            assert shutdown_calls == [1, 2]

            proxy._mark_engine_lost("simulated loss")
            assert signals_sent == [signal.SIGINT]
            # The launcher callback must not mark proxy.doing_shutdown before shutdown() runs.
            assert proxy.doing_shutdown is False
            with pytest.raises(EngineDeadError):
                proxy.set_on_engine_lost(lambda _p: None)

            async def _check_post_loss_http() -> None:
                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://testserver", timeout=10.0
                ) as client:
                    r_health = await client.get("/health")
                    assert r_health.status_code == 503
                    assert signals_sent == [signal.SIGINT]

                    r_chat = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "external-custom-engine-v1",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 2,
                        },
                    )
                    assert r_chat.status_code == 503, r_chat.text

            asyncio.run(_check_post_loss_http())

            # Reverse ordering race: a concurrent /health probe observes _fatal_error and raises
            # SIGINT first, then _stop_on_engine_lost runs afterwards — SIGINT must still fire once.
            signals_sent.clear()
            server._shutdown_signaled = False
            proxy._set_fatal_error(RuntimeError("race loss"))
            assert proxy.doing_shutdown is False

            async def _check_health_then_callback_race() -> None:
                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://testserver", timeout=10.0
                ) as client:
                    r_health = await client.get("/health")
                    assert r_health.status_code == 503

            asyncio.run(_check_health_then_callback_race())
            assert signals_sent == [signal.SIGINT]
            cb = registered_cb[0]
            assert callable(cb)
            cb(proxy)
            assert signals_sent == [signal.SIGINT]
            assert proxy.doing_shutdown is False
        finally:
            try:
                llm.shutdown()
            finally:
                _teardown_openai_server(server)

    # Verify _iteration_stats_collector_loop uses a positive polling timeout on timer wakeups
    # for external gRPC engines (so GetLoad / GetIterationStats fallback runs when session pushes
    # are unavailable), while preserving 0-timeout timer polling for local executors.
    async def _check_collector_timer_poll(external: bool) -> list[float]:
        poll_timeouts: list[float] = []
        recorded: list[dict[str, object]] = []
        loop = asyncio.get_running_loop()
        done = asyncio.Event()

        def _fake_get_stats(timeout: float = 2.0) -> list[dict[str, object]]:
            poll_timeouts.append(timeout)
            loop.call_soon_threadsafe(done.set)
            return [{"iter": 1, "numActiveRequests": 3}] if timeout > 0 else []

        with isolated_serve_env(tmp_path / f"collector_{external}") as env:
            srv = env.build_openai_server(AggConfig())
            srv.generator = SimpleNamespace(
                _executor=SimpleNamespace(is_external_grpc_engine=external),
                get_stats=_fake_get_stats,
            )
            srv._iteration_stats_poll_interval = 0.01
            srv._iteration_stats_wakeup_event = asyncio.Event()
            srv._metrics_stats_executor = None
            srv._record_iteration_stat = recorded.append

            task = asyncio.create_task(srv._iteration_stats_collector_loop())
            try:
                await asyncio.wait_for(done.wait(), timeout=2.0)
                await asyncio.sleep(0.02)
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        if external:
            assert recorded and recorded[0]["numActiveRequests"] == 3
        else:
            assert recorded == []
        return poll_timeouts

    ext_timeouts = asyncio.run(_check_collector_timer_poll(external=True))
    assert ext_timeouts and all(t > 0 for t in ext_timeouts)
    local_timeouts = asyncio.run(_check_collector_timer_poll(external=False))
    assert local_timeouts and all(t == 0 for t in local_timeouts)


def test_remote_tokenizer_revision_resolved_before_llm_args(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Remote Hub tokenizer_revision resolves before TorchLlmArgs so load & CAP-02 match."""
    from tensorrt_llm.llmapi import llm as llm_mod
    from tensorrt_llm.llmapi import utils as llmapi_utils

    model_dir = _make_minimal_model_dir(tmp_path / "rev_model")
    tok_snap_dir = _make_minimal_model_dir(tmp_path / "tok_rev_snapshot")
    download_calls: list[tuple[str, str | None]] = []

    def _fake_download(
        repo_id: str,
        allow_patterns: object = None,
        revision: str | None = None,
    ) -> Path:
        del allow_patterns
        download_calls.append((repo_id, revision))
        if revision == "bad-rev":
            raise RuntimeError("revision not found")
        return tok_snap_dir

    captured_tok_dir: list[tuple[Path | None, object]] = []
    factory_inputs: list[object] = []

    class _StopAfterArgs(RuntimeError):
        pass

    def _fake_tokenizer_factory(tok_input: object, **kwargs: object) -> TokenizerBase:
        del kwargs
        factory_inputs.append(tok_input)
        return _WrappedChatTokenizer()

    def _fake_build_model(self: object) -> None:
        captured_tok_dir.append(
            (getattr(self, "_tokenizer_dir", None), getattr(self.args, "tokenizer", None))
        )
        raise _StopAfterArgs()

    from tensorrt_llm.llmapi import llm_args as llm_args_mod

    monkeypatch.setattr(llmapi_utils, "download_hf_partial", _fake_download)
    monkeypatch.setattr(llm_args_mod, "tokenizer_factory", _fake_tokenizer_factory)
    monkeypatch.setattr(llm_mod._TorchLLM, "_build_model", _fake_build_model)
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "127.0.0.1:50051")

    # 1. Explicit Hub tokenizer + tokenizer_revision resolves to snapshot before TorchLlmArgs.
    with pytest.raises(_StopAfterArgs):
        LLM(
            model=str(model_dir),
            tokenizer="org/custom-tokenizer",
            tokenizer_revision="v2-tok",
            skip_tokenizer_init=False,
        )
    assert download_calls == [("org/custom-tokenizer", "v2-tok")]
    assert factory_inputs == [tok_snap_dir]
    assert len(captured_tok_dir) == 1 and captured_tok_dir[0][0] == tok_snap_dir

    # 2. Distinct Hub tokenizer does NOT inherit model revision when tokenizer_revision is omitted.
    download_calls.clear()
    factory_inputs.clear()
    captured_tok_dir.clear()
    with pytest.raises(_StopAfterArgs):
        LLM(
            model="org/base-model",
            revision="model-only-rev",
            tokenizer="org/separate-tokenizer",
            skip_tokenizer_init=False,
        )
    assert download_calls == [("org/separate-tokenizer", None)]
    assert factory_inputs == [tok_snap_dir]

    download_calls.clear()
    with pytest.raises(_StopAfterArgs):
        LLM(model="org/model", revision="pinned", tokenizer="org/model/")
    assert download_calls == [("org/model", "pinned")]

    # 3. tokenizer=None + explicit tokenizer_revision resolves model repo at tokenizer_revision.
    download_calls.clear()
    factory_inputs.clear()
    captured_tok_dir.clear()
    with pytest.raises(_StopAfterArgs):
        LLM(
            model="org/base-model",
            revision="model-rev",
            tokenizer=None,
            tokenizer_revision="tok-only-rev",
            skip_tokenizer_init=False,
        )
    assert download_calls == [("org/base-model", "tok-only-rev")]
    assert factory_inputs == [tok_snap_dir]
    assert len(captured_tok_dir) == 1 and captured_tok_dir[0][0] == tok_snap_dir

    # 4. Single-segment Hub tokenizer ID (e.g. "gpt2") with tokenizer_revision also resolves.
    download_calls.clear()
    factory_inputs.clear()
    captured_tok_dir.clear()
    with pytest.raises(_StopAfterArgs):
        LLM(
            model=str(model_dir),
            tokenizer="gpt2",
            tokenizer_revision="v1-gpt2",
            skip_tokenizer_init=False,
        )
    assert download_calls == [("gpt2", "v1-gpt2")]
    assert factory_inputs == [tok_snap_dir]
    assert len(captured_tok_dir) == 1 and captured_tok_dir[0][0] == tok_snap_dir

    # 5. custom_tokenizer with only model revision resolves the pinned model snapshot too.
    custom_loader_calls: list[tuple[str, object]] = []

    def _fake_load_custom_tokenizer(alias: str, path: object, **kwargs: object) -> TokenizerBase:
        del kwargs
        custom_loader_calls.append((alias, path))
        return _WrappedChatTokenizer()

    monkeypatch.setattr(llm_args_mod, "load_custom_tokenizer", _fake_load_custom_tokenizer)
    download_calls.clear()
    captured_tok_dir.clear()
    with pytest.raises(_StopAfterArgs):
        LLM(
            model="org/base-model",
            revision="model-pinned-rev",
            custom_tokenizer="deepseek_v32",
            skip_tokenizer_init=False,
        )
    assert download_calls == [("org/base-model", "model-pinned-rev")]
    assert custom_loader_calls == [("deepseek_v32", tok_snap_dir)]
    assert len(captured_tok_dir) == 1 and captured_tok_dir[0][0] == tok_snap_dir

    # 6. custom_tokenizer without any revision skips pre-resolution download.
    download_calls.clear()
    custom_loader_calls.clear()
    captured_tok_dir.clear()
    with pytest.raises(_StopAfterArgs):
        LLM(
            model="org/base-model",
            custom_tokenizer="deepseek_v32",
            skip_tokenizer_init=False,
        )
    assert download_calls == []
    assert custom_loader_calls == [("deepseek_v32", "org/base-model")]

    # 7. Failed explicit tokenizer_revision fails fast with ValueError instead of silent fallback.
    download_calls.clear()
    with pytest.raises(ValueError, match="Failed to resolve tokenizer snapshot"):
        LLM(
            model=str(model_dir),
            tokenizer="org/custom-tokenizer",
            tokenizer_revision="bad-rev",
        )


def test_external_engine_frontend_prometheus_metrics_without_engine_perf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prometheus request metrics populate via frontend steady clock when engine omits metrics.perf."""
    from datetime import timedelta

    from test_common.engine_client import make_stub_proxy

    from tensorrt_llm.contracts.engine.v1 import wire_codec
    from tensorrt_llm.executor import GenerationRequest, GenerationResult
    from tensorrt_llm.llmapi.engine_client import grpc_proxy as grpc_proxy_mod
    from tensorrt_llm.metrics.collector import FINISH_REASON_LABEL
    from tensorrt_llm.metrics.enums import MetricNames

    proxy = make_stub_proxy(endpoint="127.0.0.1:50051", max_queued_responses=64)

    clock_ticks = iter([100.25, 100.75])
    monkeypatch.setattr(
        grpc_proxy_mod, "get_steady_clock_now_in_seconds", lambda: next(clock_ticks)
    )

    req = GenerationRequest(
        prompt_token_ids=[10, 20, 30],
        sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
        streaming=True,
        arrival_time=timedelta(seconds=100.0),
    )
    req.set_id(77)
    res = GenerationResult(
        req,
        background_error_handler=proxy._handle_background_error,
        executor=proxy,
    )
    with proxy._results_lock:
        proxy._results[77] = res
        proxy._client_to_handle[77] = 77
        proxy._handle_to_client[77] = 77
        proxy._client_session_gen[77] = 1

    # Step 1: non-final row carrying first token (no engine perf_metrics extra).
    proxy._on_frame_rows(
        1,
        [
            wire_codec.FrameRow(
                handle=77,
                seq=0,
                tokens=[41],
                finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                extra=None,
            )
        ],
    )
    # Step 1 must NOT be wrapped as sequence-final even when C++ nanobind FinishReason is active.
    assert len(res.queue._aq._q if hasattr(res.queue, "_aq") else res.queue.queue) == 1
    first_item = (res.queue._aq._q if hasattr(res.queue, "_aq") else res.queue.queue)[0]
    assert not hasattr(first_item, "request_perf_metrics")

    # Step 2: final row carrying second token (still no engine perf_metrics extra).
    proxy._on_frame_rows(
        2,
        [
            wire_codec.FrameRow(
                handle=77,
                seq=0,
                tokens=[42],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
                extra=None,
            )
        ],
    )

    final_res = res.result(timeout=5.0)
    assert final_res.outputs[0].token_ids == [41, 42]
    assert final_res.outputs[0].request_perf_metrics is None
    assert len(final_res.candidate_metrics) == 1
    metrics = final_res.candidate_metrics[0]
    assert metrics[FINISH_REASON_LABEL] == "stop"
    assert metrics[MetricNames.PROMPT_TOKENS] == 3
    assert metrics[MetricNames.GENERATION_TOKENS] == 2
    assert metrics[MetricNames.TTFT] == pytest.approx(0.25)
    assert metrics[MetricNames.E2E] == pytest.approx(0.75)
    assert metrics[MetricNames.TPOT] == pytest.approx(0.5)


def test_remote_engine_rejects_disagg_cluster_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Require --server_role when a YAML disagg_cluster is given for a remote engine frontend."""
    from tensorrt_llm.llmapi.disagg_utils import ServerRole

    monkeypatch.setattr(serve_mod, "get_is_diffusion_only_model", Mock(return_value=False))
    launch = Mock()
    monkeypatch.setattr(serve_mod, "launch_server", launch)
    config = tmp_path / "cluster.yaml"
    config.write_text("disagg_cluster:\n  cluster_uri: etcd://localhost:2379\n", encoding="utf-8")
    result = CliRunner().invoke(
        serve_mod.serve,
        [str(tmp_path), "--config", str(config)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert result.exit_code == 2, result.output
    assert "TLLM_ENGINE_ENDPOINT requires --server_role" in result.output
    launch.assert_not_called()

    result_ok = CliRunner().invoke(
        serve_mod.serve,
        [str(tmp_path), "--server_role", "context", "--config", str(config)],
        env={"TLLM_ENGINE_ENDPOINT": "127.0.0.1:50051"},
    )
    assert result_ok.exit_code == 0, result_ok.exception or result_ok.output
    launch.assert_called_once()
    assert launch.call_args.kwargs["server_role"] == ServerRole.CONTEXT
    assert launch.call_args.kwargs["disagg_cluster_config"] is not None


@pytest.mark.parametrize(
    "mm_encoder_only,post_processor_hook,gen_prompt_tail_tokens,option",
    [
        (True, None, None, "mm_encoder_only=True"),
        (False, "my.mod:hook", None, "post_processor_hook"),
        (False, None, 4, "gen_prompt_tail_tokens"),
    ],
)
def test_llm_rejects_remote_options_before_downloads_or_proxy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mm_encoder_only: bool,
    post_processor_hook: str | None,
    gen_prompt_tail_tokens: int | None,
    option: str,
) -> None:
    """Reject local-only options before fetching a tokenizer or opening a gRPC channel."""
    from tensorrt_llm.executor import GenerationExecutor
    from tensorrt_llm.llmapi import utils as llmapi_utils

    def _unexpected_call(*args: object, **kwargs: object) -> None:
        pytest.fail("Unexpected download or executor creation")

    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "127.0.0.1:50051")
    monkeypatch.setattr(llmapi_utils, "download_hf_partial", _unexpected_call)
    monkeypatch.setattr(GenerationExecutor, "create", _unexpected_call)
    with pytest.raises(ValueError, match=f"{option} is not supported with TLLM_ENGINE_ENDPOINT"):
        LLM(
            model=str(tmp_path),
            tokenizer="org/remote-tokenizer",
            mm_encoder_only=mm_encoder_only,
            post_processor_hook=post_processor_hook,
            gen_prompt_tail_tokens=gen_prompt_tail_tokens,
        )

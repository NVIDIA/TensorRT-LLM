# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for report_usage(), background reporter, thread lifecycle, and heartbeat."""

import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel, Field

from tensorrt_llm.usage import usage_lib
from tensorrt_llm.usage.config import UsageContext


@pytest.fixture(autouse=True)
def _reset_process_telemetry_state():
    """Keep process-scoped telemetry state isolated between unit tests."""
    usage_lib._SESSION = None
    usage_lib._SESSION_DISABLED = False
    usage_lib._SESSION_LOCK = threading.Lock()
    usage_lib._REPORTER_STARTED = False
    usage_lib._REPORTER_ACTIVE = False
    usage_lib._REPORTER_LOCK = threading.Lock()
    usage_lib._HEARTBEAT_STOP = threading.Event()
    usage_lib._PROCESS_PID = os.getpid()
    yield
    usage_lib._HEARTBEAT_STOP.set()
    session = usage_lib._SESSION
    if session is not None:
        session.disable()
        if isinstance(session.terminal_thread, threading.Thread):
            session.terminal_thread.join(timeout=2)
            assert not session.terminal_thread.is_alive()
    usage_lib._SESSION = None
    usage_lib._SESSION_DISABLED = False
    usage_lib._REPORTER_STARTED = False
    usage_lib._REPORTER_ACTIVE = False


pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("attempts,created", [(0, 0), (1, 0), (2, 0), (1, 1)])
@pytest.mark.parametrize("prestarted_sender", [False, True])
def test_startup_context_is_correlated_and_conservative(
    monkeypatch, enable_telemetry, attempts, created, prestarted_sender
):
    sent = []
    monkeypatch.setattr(usage_lib, "_send_to_gxt", sent.append)
    monkeypatch.setattr(
        usage_lib, "bounded_gpu_fields", lambda deadline: {"gpuCount": 1, "gpuName": "GPU"}
    )
    usage_lib.apply_usage_session_config(
        default_usage_context="cli_serve", lifecycle_phase="config_validation"
    )
    if prestarted_sender:
        with usage_lib._REPORTER_LOCK:
            usage_lib._start_terminal_sender(usage_lib._SESSION)
        assert usage_lib._SESSION.terminal_thread is not None
    if not attempts:
        usage_lib._mark_llm_startup()
    for _ in range(attempts):
        usage_lib.record_llm_initialization_attempt()
    usage_lib._capture_startup_context(
        requested={
            "backend": "pytorch",
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": True,
            "dtype": "/home/private",
            "model": "/home/private/model",
        },
    )
    if created:
        usage_lib.record_llm_initialized()
    usage_lib.report_exit(usage_lib.TerminalOutcome("exception", exit_code_known=True, exit_code=1))
    assert len(sent) == 1
    events = sent[0]["events"]
    assert events[-1]["name"] == "trtllm_exit_report"
    assert len(events) == (1 if created else 2)
    if not created:
        params = events[0]["parameters"]
        meta = json.loads(params["llmApiConfigMetaJson"])
        assert meta["report_context"] == "pre_initialization_exit"
        assert params["tensorParallelSize"] == (2 if attempts <= 1 else 0)
        assert params["pipelineParallelSize"] == 0
        assert params["featuresJson"] == params["llmApiConfigJson"] == "{}"
        assert params["gpuCount"] == 1
        assert events[0]["ts"] == events[1]["ts"]
        assert "private" not in json.dumps(sent)
        assert not usage_lib._REPORTER_STARTED


def test_startup_context_preserves_exit_on_collection_failure(monkeypatch, enable_telemetry):
    sent = []
    monkeypatch.setattr(usage_lib, "_send_to_gxt", sent.append)

    def fail(deadline):
        raise RuntimeError("optional discovery failed")

    monkeypatch.setattr(usage_lib, "bounded_gpu_fields", fail)
    usage_lib.record_llm_initialization_attempt()
    usage_lib.report_exit(usage_lib.TerminalOutcome("unknown"))
    assert [event["name"] for event in sent[0]["events"]] == ["trtllm_exit_report"]


@pytest.mark.parametrize("case", ["help", "supervisor", "late_opt_out", "duplicate"])
def test_startup_context_delivery_guards(monkeypatch, enable_telemetry, case):
    sent = []
    monkeypatch.setattr(usage_lib, "_send_to_gxt", sent.append)

    def gpu_fields(deadline):
        if case == "late_opt_out":
            monkeypatch.setenv("TRTLLM_NO_USAGE_STATS", "1")
        return {}

    monkeypatch.setattr(usage_lib, "bounded_gpu_fields", gpu_fields)
    usage_lib.apply_usage_session_config(
        default_usage_context="cli_serve", lifecycle_phase="config_validation"
    )
    usage_lib._mark_llm_startup()
    outcome = usage_lib.TerminalOutcome(
        "clean" if case == "help" else "exception",
        reporting_source="supervisor" if case == "supervisor" else "self",
    )
    assert usage_lib.report_exit(outcome)
    assert not usage_lib.report_exit(outcome)
    if case in ("help", "late_opt_out"):
        assert not sent
    else:
        assert len(sent) == 1
        assert len(sent[0]["events"]) == (1 if case == "supervisor" else 2)


@pytest.mark.parametrize("mark_startup", [False, True])
def test_startup_context_capture_does_not_enable_reporting(enable_telemetry, mark_startup):
    usage_lib.apply_usage_session_config(lifecycle_phase="config_validation")
    usage_lib._capture_startup_context(requested={"backend": "pytorch"})
    if mark_startup:
        usage_lib._mark_llm_startup()
        usage_lib._mark_llm_startup()
    snapshot, _ = usage_lib._SESSION.claim_terminal(usage_lib.TerminalOutcome("exception"))
    assert ("startup_context" in snapshot) is mark_startup
    if mark_startup:
        assert snapshot["startup_context"] == {"backend": "pytorch"}


@pytest.mark.parametrize("requested_snapshot", [False, True])
def test_startup_context_validated_snapshot(enable_telemetry, requested_snapshot):
    usage_lib.record_llm_initialization_attempt()
    if requested_snapshot:
        usage_lib._capture_startup_context(requested={"backend": "pytorch"})

    class Args(BaseModel):
        backend: Literal["pytorch"] = "pytorch"
        dtype: Literal["float16"] = "float16"
        model: str = "/home/private/model"

    args = Args()
    usage_lib._capture_startup_context(llm_args=args)
    fields = usage_lib._SESSION.startup_context
    assert fields["dtype"] == "float16"
    assert json.loads(fields["llmApiConfigJson"]) == {"backend": "pytorch", "dtype": "float16"}
    assert "private" not in json.dumps(fields)
    assert json.loads(fields["llmApiConfigMetaJson"])["capture_succeeded"]
    assert json.loads(fields["llmApiConfigMetaJson"])["source"] == "validated_pre_initialization"
    assert "architectureClassName" not in fields
    usage_lib._capture_startup_context(
        pretrained_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
    )
    assert fields["architectureClassName"] == "LlamaForCausalLM"


@pytest.mark.parametrize("stop", ["second_attempt", "initialized", "terminal", "disabled"])
def test_startup_context_rejects_late_capture(monkeypatch, enable_telemetry, stop):
    usage_lib.record_llm_initialization_attempt()
    usage_lib._capture_startup_context(requested={"backend": "pytorch"})
    session = usage_lib._SESSION

    def collect_architecture(config):
        if stop == "second_attempt":
            session.record_llm_initialization_attempt()
        elif stop == "initialized":
            session.record_llm_initialized()
        elif stop == "terminal":
            session.claim_terminal(usage_lib.TerminalOutcome("exception"))
        else:
            session.disable()
        return "LlamaForCausalLM", ""

    monkeypatch.setattr(usage_lib, "_architecture_telemetry_fields", collect_architecture)
    usage_lib._capture_startup_context(pretrained_config=object())
    usage_lib._capture_startup_context(requested={"backend": "tensorrt"})
    assert session.startup_context == ({} if stop == "second_attempt" else {"backend": "pytorch"})


@pytest.fixture
def reporter_session(enable_telemetry):
    """Create the session required by the background reporter."""
    assert usage_lib.apply_usage_session_config()


# ---------------------------------------------------------------------------
# Console notification tests
# ---------------------------------------------------------------------------


class TestNotification:
    def test_usage_notification_shown(self, monkeypatch, caplog, enable_telemetry):
        """Notification is logged when telemetry is enabled."""
        usage_lib._NOTIFICATION_SHOWN.clear()
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)

        mock_thread = MagicMock()
        with patch("tensorrt_llm.usage.usage_lib.threading.Thread", return_value=mock_thread):
            with caplog.at_level(logging.INFO, logger="tensorrt_llm"):
                usage_lib.report_usage()

        assert "anonymous usage data" in caplog.text

    def test_usage_notification_not_shown_when_disabled(self, monkeypatch, caplog):
        """Notification is NOT shown when telemetry is disabled."""
        usage_lib._NOTIFICATION_SHOWN.clear()
        monkeypatch.setenv("TRTLLM_NO_USAGE_STATS", "1")

        with caplog.at_level(logging.INFO, logger="tensorrt_llm"):
            usage_lib.report_usage()

        assert "anonymous usage data" not in caplog.text


# ---------------------------------------------------------------------------
# Thread lifecycle tests
# ---------------------------------------------------------------------------


class TestReportUsage:
    def test_spawns_daemon_thread(self, monkeypatch, enable_telemetry):
        """report_usage() spawns a daemon thread named 'trtllm-usage-stats'."""
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)
        usage_lib._NOTIFICATION_SHOWN.set()

        mock_thread = MagicMock()
        with patch(
            "tensorrt_llm.usage.usage_lib.threading.Thread", return_value=mock_thread
        ) as thread_cls:
            usage_lib.report_usage()
            assert thread_cls.call_count == 2
            call_kwargs = thread_cls.call_args
            assert call_kwargs.kwargs["daemon"] is True
            assert call_kwargs.kwargs["name"] == "trtllm-usage-stats"
            assert mock_thread.start.call_count == 2

    def test_noop_when_disabled(self, monkeypatch):
        """report_usage() does nothing when telemetry is disabled."""
        monkeypatch.setenv("TRTLLM_NO_USAGE_STATS", "1")
        with patch("tensorrt_llm.usage.usage_lib.threading.Thread") as thread_cls:
            usage_lib.report_usage()
            thread_cls.assert_not_called()

    def test_fail_silent(self, monkeypatch, enable_telemetry):
        """report_usage() never raises, even if thread creation fails."""
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)
        usage_lib._NOTIFICATION_SHOWN.set()

        with patch(
            "tensorrt_llm.usage.usage_lib.threading.Thread", side_effect=RuntimeError("boom")
        ):
            usage_lib.report_usage()  # Must not raise

    def test_report_usage_passes_args(self, monkeypatch, enable_telemetry):
        """report_usage() passes llm_args and pretrained_config to thread."""
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)
        usage_lib._NOTIFICATION_SHOWN.set()

        mock_args = MagicMock()
        mock_config = MagicMock()
        mock_thread = MagicMock()

        with patch(
            "tensorrt_llm.usage.usage_lib.threading.Thread", return_value=mock_thread
        ) as thread_cls:
            usage_lib.report_usage(
                llm_args=mock_args,
                pretrained_config=mock_config,
            )
            call_args = thread_cls.call_args
            assert call_args.kwargs["target"].__name__ == "_background_reporter"
            assert call_args.kwargs["args"] == (mock_args, mock_config, "")

    def test_report_usage_telemetry_disabled_no_thread(self, monkeypatch):
        """report_usage with TelemetryConfig(disabled=True) should not start a thread."""
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)

        telemetry_config = SimpleNamespace(disabled=True)

        initial_count = threading.active_count()
        usage_lib.report_usage(telemetry_config=telemetry_config)
        assert threading.active_count() == initial_count

    def test_get_trtllm_version_returns_string(self):
        """_get_trtllm_version returns a string."""
        result = usage_lib._get_trtllm_version()
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Duplicate reporter guard tests
# ---------------------------------------------------------------------------


class TestDuplicateReporterGuard:
    def test_second_call_is_noop(self, monkeypatch, enable_telemetry):
        """Calling report_usage() twice starts each sender only once."""
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)
        usage_lib._NOTIFICATION_SHOWN.set()

        mock_thread = MagicMock()
        with patch(
            "tensorrt_llm.usage.usage_lib.threading.Thread", return_value=mock_thread
        ) as thread_cls:
            usage_lib.report_usage()
            usage_lib.report_usage()  # second call should be a no-op
            assert thread_cls.call_count == 2

    def test_guard_resets_on_thread_failure(self, monkeypatch, enable_telemetry):
        """_REPORTER_STARTED resets if thread creation fails, allowing retry."""
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)
        usage_lib._NOTIFICATION_SHOWN.set()

        # First call: thread creation fails
        with patch(
            "tensorrt_llm.usage.usage_lib.threading.Thread",
            side_effect=RuntimeError("too many threads"),
        ):
            usage_lib.report_usage()  # should not raise

        assert not usage_lib._REPORTER_STARTED

        # Second call: thread creation succeeds
        mock_thread = MagicMock()
        with patch(
            "tensorrt_llm.usage.usage_lib.threading.Thread", return_value=mock_thread
        ) as thread_cls:
            usage_lib.report_usage()
            assert thread_cls.call_count == 2
            assert mock_thread.start.call_count == 2


# ---------------------------------------------------------------------------
# Heartbeat interval tests
# ---------------------------------------------------------------------------


class TestHeartbeatInterval:
    def test_default_value(self, monkeypatch):
        """Default heartbeat interval is 600."""
        monkeypatch.delenv("TRTLLM_USAGE_HEARTBEAT_INTERVAL", raising=False)
        assert usage_lib._get_heartbeat_interval() == 600

    def test_custom_value(self, monkeypatch):
        """Custom heartbeat interval is parsed correctly."""
        monkeypatch.setenv("TRTLLM_USAGE_HEARTBEAT_INTERVAL", "120")
        assert usage_lib._get_heartbeat_interval() == 120

    def test_invalid_value_falls_back(self, monkeypatch):
        """Invalid env var falls back to 600 instead of crashing."""
        monkeypatch.setenv("TRTLLM_USAGE_HEARTBEAT_INTERVAL", "abc")
        assert usage_lib._get_heartbeat_interval() == 600

    def test_empty_value_falls_back(self, monkeypatch):
        """Empty env var falls back to 600."""
        monkeypatch.setenv("TRTLLM_USAGE_HEARTBEAT_INTERVAL", "")
        assert usage_lib._get_heartbeat_interval() == 600


# ---------------------------------------------------------------------------
# Env vars read at call time tests
# ---------------------------------------------------------------------------


class TestEnvVarCallTime:
    def test_stats_server_reads_at_call_time(self, monkeypatch):
        """Stats server URL is read at call time, not import time."""
        monkeypatch.setenv(
            "TRTLLM_USAGE_STATS_SERVER", "https://events.gfestage.nvidia.com/v1.1/events/json"
        )
        assert (
            usage_lib._get_stats_server() == "https://events.gfestage.nvidia.com/v1.1/events/json"
        )

    def test_stats_server_default(self, monkeypatch):
        """Default stats server is the GXT endpoint."""
        monkeypatch.delenv("TRTLLM_USAGE_STATS_SERVER", raising=False)
        assert usage_lib._get_stats_server() == "https://events.gfe.nvidia.com/v1.1/events/json"

    def test_stats_server_rejects_non_nvidia_domain(self, monkeypatch):
        """Non-nvidia.com domains fall back to the default endpoint."""
        monkeypatch.setenv("TRTLLM_USAGE_STATS_SERVER", "https://evil.example.com/capture")
        assert usage_lib._get_stats_server() == usage_lib._DEFAULT_ENDPOINT

    def test_stats_server_rejects_http(self, monkeypatch):
        """HTTP (non-TLS) endpoints fall back to the default."""
        monkeypatch.setenv(
            "TRTLLM_USAGE_STATS_SERVER", "http://events.gfe.nvidia.com/v1.1/events/json"
        )
        assert usage_lib._get_stats_server() == usage_lib._DEFAULT_ENDPOINT

    def test_stats_server_rejects_garbage(self, monkeypatch):
        """Garbage URLs fall back to the default."""
        monkeypatch.setenv("TRTLLM_USAGE_STATS_SERVER", "not-a-url")
        assert usage_lib._get_stats_server() == usage_lib._DEFAULT_ENDPOINT

    def test_stats_server_accepts_nvidia_subdomain(self, monkeypatch):
        """Any *.nvidia.com HTTPS URL is accepted."""
        monkeypatch.setenv(
            "TRTLLM_USAGE_STATS_SERVER", "https://telemetry.internal.nvidia.com/v2/events"
        )
        assert usage_lib._get_stats_server() == "https://telemetry.internal.nvidia.com/v2/events"


# ---------------------------------------------------------------------------
# Notice text accuracy tests
# ---------------------------------------------------------------------------


class TestNoticeText:
    def test_notice_does_not_claim_no_model_names(self):
        """Notice no longer claims 'no model names' since arch class is collected."""
        assert "No model names" not in usage_lib._USAGE_NOTICE
        assert "No user-identifying information" in usage_lib._USAGE_NOTICE


# ---------------------------------------------------------------------------
# Ingress point reporter tests
# ---------------------------------------------------------------------------


class TestIngressPointReporter:
    """Tests for usage_context flowing through report_usage()."""

    def test_report_usage_passes_usage_context_to_thread(self, monkeypatch, enable_telemetry):
        """report_usage() passes usage_context string to background thread."""
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)
        usage_lib._NOTIFICATION_SHOWN.set()

        mock_thread = MagicMock()
        mock_config = MagicMock()
        mock_config.disabled = False
        mock_config.usage_context = UsageContext.CLI_SERVE

        with patch(
            "tensorrt_llm.usage.usage_lib.threading.Thread",
            return_value=mock_thread,
        ) as thread_cls:
            usage_lib.report_usage(telemetry_config=mock_config)
            call_args = thread_cls.call_args
            assert call_args.kwargs["args"][2] == "cli_serve"

    def test_report_usage_none_config_sends_empty_context(self, monkeypatch, enable_telemetry):
        """report_usage(telemetry_config=None) sends empty usage_context."""
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)
        usage_lib._NOTIFICATION_SHOWN.set()

        mock_thread = MagicMock()
        with patch(
            "tensorrt_llm.usage.usage_lib.threading.Thread",
            return_value=mock_thread,
        ) as thread_cls:
            usage_lib.report_usage(telemetry_config=None)
            call_args = thread_cls.call_args
            assert call_args.kwargs["args"][2] == ""

    @pytest.mark.parametrize(
        "invalid_context",
        ["plain_string", SimpleNamespace(value="cli_serve"), object()],
    )
    def test_arbitrary_usage_context_falls_back(self, invalid_context):
        """Only enum-backed categorical ingress values reach telemetry."""
        disabled, usage_context = usage_lib._telemetry_settings(
            SimpleNamespace(disabled=False, usage_context=invalid_context),
            default_usage_context=UsageContext.LLM_CLASS.value,
        )

        assert disabled is False
        assert usage_context == UsageContext.LLM_CLASS.value

    def test_report_usage_disabled_via_telemetry_config(self, monkeypatch):
        """report_usage with TelemetryConfig(disabled=True) is a no-op."""
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)

        mock_config = MagicMock()
        mock_config.disabled = True

        with patch("tensorrt_llm.usage.usage_lib.threading.Thread") as thread_cls:
            usage_lib.report_usage(telemetry_config=mock_config)
            thread_cls.assert_not_called()


# ---------------------------------------------------------------------------
# Architecture privacy integration tests
# ---------------------------------------------------------------------------


class TestArchitecturePrivacy:
    """Verify the initial wire payload never contains an unknown raw name."""

    def test_background_reporter_hashes_unknown_architecture(self, reporter_session: None) -> None:
        private_architecture = "InternalCustomerModelForCausalLM"
        pretrained_config = SimpleNamespace(architectures=[private_architecture])
        captured = {}

        def fake_send(payload: dict[str, object]) -> None:
            captured.update(payload)

        stop_event = threading.Event()
        stop_event.set()

        with (
            patch.object(usage_lib, "_send_to_gxt", side_effect=fake_send),
            patch.object(usage_lib, "_HEARTBEAT_STOP", stop_event),
        ):
            usage_lib._background_reporter(None, pretrained_config, "")

        params = captured["events"][0]["parameters"]
        assert params["architectureClassName"] == ""
        assert params["architectureClassHash"].startswith("sha256:")
        assert private_architecture not in json.dumps(captured)


# ---------------------------------------------------------------------------
# _clamp_str integration tests
# ---------------------------------------------------------------------------


class TestClampStrIntegration:
    """Verify _background_reporter() clamps long strings to schema limits."""

    def test_background_reporter_clamps_long_platform_string(self, reporter_session):
        """Long platform string does not cause ValidationError; len <= 256."""
        long_platform = "x" * 300

        captured = {}

        def fake_send(payload):
            captured.update(payload)

        stop_event = threading.Event()
        stop_event.set()

        with (
            patch.object(
                usage_lib,
                "_collect_system_info",
                return_value={
                    "platform": long_platform,
                    "python_version": "3.12.0",
                    "cpu_architecture": "x86_64",
                    "cpu_count": 8,
                },
            ),
            patch.object(usage_lib, "_send_to_gxt", side_effect=fake_send),
            patch.object(usage_lib, "_HEARTBEAT_STOP", stop_event),
        ):
            usage_lib._background_reporter(None, None, "")

        assert captured, "No payload was captured"
        params = captured["events"][0]["parameters"]
        assert len(params["platform"]) <= 256


# ---------------------------------------------------------------------------
# Disaggregated serving metadata tests
# ---------------------------------------------------------------------------


class TestDisaggMetadata:
    """Verify disagg correlation accepts UUIDs but excludes arbitrary identifying text."""

    @pytest.mark.parametrize(
        ("deployment_id", "expected"),
        [
            (None, ""),
            ("", ""),
            ("/home/alice/model", ""),
            ("alice@example.com", ""),
            ("a" * 128, ""),
            ("7cd46f928e324879b82a7cabd3c0ecd", ""),
            ("7cd46f928e324879b82a7cabd3c0ecdZ", ""),
            ("7cd46f928e324879b82a7cabd3c0ecde", "7cd46f928e324879b82a7cabd3c0ecde"),
            ("7CD46F92-8E32-4879-B82A-7CABD3C0ECDE", "7cd46f928e324879b82a7cabd3c0ecde"),
        ],
    )
    def test_deployment_id_validated_in_payloads(
        self, monkeypatch, reporter_session, deployment_id, expected
    ):
        """Initial, heartbeat, and exit payloads contain only normalized UUIDs or empty IDs."""
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        if deployment_id is None:
            monkeypatch.delenv("TRTLLM_DISAGG_DEPLOYMENT_ID", raising=False)
        else:
            monkeypatch.setenv("TRTLLM_DISAGG_DEPLOYMENT_ID", deployment_id)
        assert usage_lib._empty_event_snapshot()["deploymentId"] == expected
        captured = []
        stop_event = MagicMock()
        stop_event.wait.side_effect = [False, True]

        with (
            patch.object(usage_lib, "_send_to_gxt", side_effect=captured.append),
            patch.object(usage_lib, "_HEARTBEAT_STOP", stop_event),
        ):
            usage_lib._background_reporter(None, None, "")
            usage_lib.report_exit(usage_lib.TerminalOutcome("clean", exit_code_known=True))

        events = [event for payload in captured for event in payload["events"]]
        assert [event["name"] for event in events] == [
            "trtllm_initial_report",
            "trtllm_heartbeat",
            "trtllm_exit_report",
        ]
        for event in events:
            assert event["parameters"]["disaggRole"] == "context"
            assert event["parameters"]["deploymentId"] == expected
        if deployment_id and not expected:
            assert deployment_id not in json.dumps(captured)

    def test_disagg_payload_includes_llm_api_config_json(self, monkeypatch, reporter_session):
        """Disagg payloads retain sanitized LLM API config JSON fields."""

        class _DisaggTelemetryArgs(BaseModel):
            tensor_parallel_size: int = Field(
                default=2, json_schema_extra={"telemetry": {"kind": "value"}}
            )

        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
        deployment_id = usage_lib.uuid.uuid4()
        monkeypatch.setenv("TRTLLM_DISAGG_DEPLOYMENT_ID", deployment_id.hex)

        captured = {}

        def fake_send(payload):
            captured.update(payload)

        stop_event = threading.Event()
        stop_event.set()

        with (
            patch.object(usage_lib, "_send_to_gxt", side_effect=fake_send),
            patch.object(usage_lib, "_HEARTBEAT_STOP", stop_event),
        ):
            usage_lib._background_reporter(_DisaggTelemetryArgs(), None, "cli_serve")

        assert captured, "No payload was captured"
        params = captured["events"][0]["parameters"]
        assert params["disaggRole"] == "generation"
        assert params["deploymentId"] == deployment_id.hex
        assert json.loads(params["llmApiConfigJson"]) == {"tensor_parallel_size": 2}
        meta = json.loads(params["llmApiConfigMetaJson"])
        assert meta["capture_succeeded"] is True
        assert meta["args_class"] == "_DisaggTelemetryArgs"


class TestDisaggMetadataEmpty:
    """Verify empty defaults when disagg env vars are unset (non-disagg mode)."""

    def test_disagg_fields_empty_when_unset(self, monkeypatch, reporter_session):
        """Without disagg env vars, disaggRole and deploymentId are empty strings."""
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
        monkeypatch.delenv("TRTLLM_DISAGG_DEPLOYMENT_ID", raising=False)

        captured = {}

        def fake_send(payload):
            captured.update(payload)

        stop_event = threading.Event()
        stop_event.set()

        with (
            patch.object(usage_lib, "_send_to_gxt", side_effect=fake_send),
            patch.object(usage_lib, "_HEARTBEAT_STOP", stop_event),
        ):
            usage_lib._background_reporter(None, None, "")

        assert captured, "No payload was captured"
        params = captured["events"][0]["parameters"]
        assert params["disaggRole"] == ""
        assert params["deploymentId"] == ""


# ---------------------------------------------------------------------------
# Rank-0 guard tests
# ---------------------------------------------------------------------------


class TestRankGuard:
    """Verify report_usage() skips reporting for non-zero MPI ranks."""

    def _setup_reporter(self, monkeypatch):
        """Reset reporter state so report_usage() can proceed."""
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)
        usage_lib._NOTIFICATION_SHOWN.set()

    def test_rank_nonzero_no_thread(self, monkeypatch, enable_telemetry):
        """report_usage() is a no-op when mpi_rank() != 0."""
        self._setup_reporter(monkeypatch)

        with (
            patch("tensorrt_llm.usage.usage_lib.threading.Thread") as thread_cls,
            patch.object(usage_lib, "_is_reporting_rank", return_value=False),
        ):
            usage_lib.report_usage()
        thread_cls.assert_not_called()

    def test_rank_zero_proceeds(self, monkeypatch, enable_telemetry):
        """report_usage() proceeds normally when mpi_rank() == 0."""
        self._setup_reporter(monkeypatch)

        mock_thread = MagicMock()
        with (
            patch(
                "tensorrt_llm.usage.usage_lib.threading.Thread",
                return_value=mock_thread,
            ) as thread_cls,
            patch.object(usage_lib, "_is_reporting_rank", return_value=True),
        ):
            usage_lib.report_usage()
            assert thread_cls.call_count == 2
            assert mock_thread.start.call_count == 2

    def test_pre_split_session_reports_after_becoming_subgroup_rank_zero(
        self, monkeypatch, enable_telemetry
    ):
        """Session setup before a communicator split does not fix its rank."""
        self._setup_reporter(monkeypatch)

        with patch.object(usage_lib, "_is_reporting_rank", return_value=False):
            assert not usage_lib._is_reporting_rank()
            assert usage_lib.apply_usage_session_config()

        mock_thread = MagicMock()
        with (
            patch.object(usage_lib, "_is_reporting_rank", return_value=True),
            patch.object(usage_lib.threading, "Thread", return_value=mock_thread) as thread_cls,
        ):
            usage_lib.report_usage()

        assert thread_cls.call_count == 2
        assert mock_thread.start.call_count == 2

    def test_rank_import_fails_proceeds(self, monkeypatch, enable_telemetry):
        """report_usage() proceeds (fail-open) when mpi_rank import fails."""
        self._setup_reporter(monkeypatch)

        mock_thread = MagicMock()
        with patch(
            "tensorrt_llm.usage.usage_lib.threading.Thread",
            return_value=mock_thread,
        ) as thread_cls:
            with patch.dict(
                "sys.modules",
                {"tensorrt_llm._utils": None},
            ):
                usage_lib.report_usage()
            assert thread_cls.call_count == 2
            assert mock_thread.start.call_count == 2

    def test_rank_import_fails_skips_known_distributed_run(self, monkeypatch, enable_telemetry):
        """An unknown rank cannot make every process in a known job report."""
        self._setup_reporter(monkeypatch)
        monkeypatch.setenv("WORLD_SIZE", "8")

        with (
            patch("tensorrt_llm.usage.usage_lib.threading.Thread") as thread_cls,
            patch.dict("sys.modules", {"tensorrt_llm._utils": None}),
        ):
            usage_lib.report_usage()

        thread_cls.assert_not_called()


# ---------------------------------------------------------------------------
# Reporter shutdown tests
# ---------------------------------------------------------------------------


class TestReporterShutdown:
    """Verify _HEARTBEAT_STOP event exits the heartbeat loop."""

    @pytest.mark.parametrize("sequence_limit", [usage_lib.schema._UINT32_MAX, 2])
    def test_heartbeats_continue_until_stopped(self, reporter_session, sequence_limit):
        """Long-lived sessions keep reporting without overflowing the wire counter."""
        heartbeat_count = 10_001
        sent = []
        with (
            patch.object(usage_lib, "_send_to_gxt", side_effect=sent.append),
            patch.object(usage_lib.schema, "_UINT32_MAX", sequence_limit),
            patch.object(usage_lib, "_get_heartbeat_interval", return_value=600),
            patch.object(
                usage_lib._HEARTBEAT_STOP,
                "wait",
                side_effect=[False] * heartbeat_count + [True],
            ) as wait,
        ):
            usage_lib._background_reporter(None, None, "")

        assert sent[0]["events"][0]["name"] == "trtllm_initial_report"
        heartbeats = [payload["events"][0] for payload in sent[1:]]
        assert len(heartbeats) == heartbeat_count
        assert all(event["name"] == "trtllm_heartbeat" for event in heartbeats)
        assert [event["parameters"]["seq"] for event in heartbeats] == [
            min(seq, sequence_limit) for seq in range(heartbeat_count)
        ]
        assert wait.call_count == heartbeat_count + 1
        assert all(call.kwargs == {"timeout": 600} for call in wait.call_args_list)

    def test_reporter_stop_event_exits_heartbeat_loop(self, reporter_session):
        """Setting _HEARTBEAT_STOP causes the heartbeat loop to exit."""
        send_count = {"n": 0}

        def counting_send(payload):
            send_count["n"] += 1

        stop_event = threading.Event()
        threading.Timer(0.1, stop_event.set).start()

        with (
            patch.object(usage_lib, "_send_to_gxt", side_effect=counting_send),
            patch.object(usage_lib, "_HEARTBEAT_STOP", stop_event),
            patch.object(usage_lib, "_get_heartbeat_interval", return_value=3600),
        ):
            usage_lib._background_reporter(None, None, "")

        assert send_count["n"] == 1

    def test_heartbeat_reads_latest_counter_snapshot(self, enable_telemetry):
        """A heartbeat reflects lifecycle changes made after session startup."""

        class _OneHeartbeat:
            def __init__(self):
                self.wait_count = 0

            def wait(self, timeout):
                del timeout
                self.wait_count += 1
                return self.wait_count > 1

        assert usage_lib.record_llm_initialization_attempt()
        assert usage_lib.record_llm_initialized()
        sent = []

        with (
            patch.object(usage_lib, "_send_to_gxt", side_effect=sent.append),
            patch.object(usage_lib, "_HEARTBEAT_STOP", _OneHeartbeat()),
        ):
            usage_lib._background_reporter(None, None, "llm_class")

        assert [payload["events"][0]["name"] for payload in sent] == [
            "trtllm_initial_report",
            "trtllm_heartbeat",
        ]
        heartbeat = sent[1]["events"][0]["parameters"]
        assert heartbeat["llmInstancesCreated"] == 1
        assert heartbeat["activeLlmInstances"] == 1


# ---------------------------------------------------------------------------
# Heartbeat fail-silent continuation test
# ---------------------------------------------------------------------------


class TestHeartbeatFailSilent:
    """Verify transient heartbeat failure doesn't kill the loop."""

    def test_heartbeat_continues_after_transient_failure(self, reporter_session):
        """OSError on one heartbeat doesn't prevent subsequent heartbeats."""
        calls = []

        def tracking_send(payload):
            calls.append(payload)
            if len(calls) == 2:  # first heartbeat (seq=0)
                raise OSError("transient network failure")

        stop = threading.Event()
        timer = threading.Timer(0.05, stop.set)
        timer.start()

        with (
            patch.object(usage_lib, "_send_to_gxt", side_effect=tracking_send),
            patch.object(usage_lib, "_HEARTBEAT_STOP", stop),
            patch.object(usage_lib, "_get_heartbeat_interval", return_value=0),
        ):
            usage_lib._background_reporter(None, None, "")

        timer.join(timeout=1)

        # call 1 = initial report, call 2 = heartbeat (failed), call 3+ = more heartbeats
        assert len(calls) >= 3, (
            f"Expected >=3 _send_to_gxt calls (loop should continue after failure), got {len(calls)}"
        )


class TestBackgroundReporterOptOut:
    def test_late_opt_out_prevents_initial_event(self, enable_telemetry):
        """A reporter waking after session deactivation sends nothing."""
        assert usage_lib.apply_usage_session_config()
        usage_lib._deactivate_usage_session()

        with patch.object(usage_lib, "_send_to_gxt") as send:
            usage_lib._background_reporter(None, None, "")

        send.assert_not_called()

    def test_opt_out_after_initial_claim_cancels_delivery(self, monkeypatch, enable_telemetry):
        """Opt-out between claiming and sending the initial event wins."""
        assert usage_lib.apply_usage_session_config()
        session = usage_lib._SESSION
        claimed = threading.Event()
        resume = threading.Event()
        original_claim = session.claim_initial

        def claim_then_pause():
            result = original_claim()
            claimed.set()
            resume.wait(timeout=5)
            return result

        monkeypatch.setattr(session, "claim_initial", claim_then_pause)
        with patch.object(usage_lib, "_send_to_gxt") as send:
            reporter = threading.Thread(
                target=usage_lib._background_reporter,
                args=(None, None, ""),
            )
            reporter.start()
            assert claimed.wait(timeout=5)
            usage_lib._deactivate_usage_session()
            resume.set()
            reporter.join(timeout=5)

        assert not reporter.is_alive()
        send.assert_not_called()

    def test_opt_out_before_heartbeat_cancels_delivery(self, enable_telemetry):
        """A heartbeat prepared before late opt-out is not delivered afterward."""
        assert usage_lib.apply_usage_session_config()

        class _OptOutBeforeHeartbeat:
            def __init__(self):
                self.wait_count = 0

            def wait(self, timeout):
                del timeout
                self.wait_count += 1
                if self.wait_count == 1:
                    usage_lib._deactivate_usage_session()
                    return False
                return True

            def set(self):
                pass

        sent = []
        with (
            patch.object(usage_lib, "_send_to_gxt", side_effect=sent.append),
            patch.object(usage_lib, "_HEARTBEAT_STOP", _OptOutBeforeHeartbeat()),
        ):
            usage_lib._background_reporter(None, None, "")

        assert [payload["events"][0]["name"] for payload in sent] == ["trtllm_initial_report"]


# ---------------------------------------------------------------------------
# Concurrent reporter start test
# ---------------------------------------------------------------------------


class TestConcurrentReporterStart:
    """Verify _REPORTER_LOCK works under real thread contention."""

    def test_concurrent_calls_spawn_single_thread(self, monkeypatch, enable_telemetry):
        """Concurrent report_usage() calls start one heartbeat and one exit sender."""
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)
        usage_lib._NOTIFICATION_SHOWN.set()

        call_count_lock = threading.Lock()
        threads_started = {"count": 0}

        mock_thread = MagicMock()

        def counting_thread(*args, **kwargs):
            with call_count_lock:
                threads_started["count"] += 1
            return mock_thread

        with (
            patch.object(
                usage_lib,
                "threading",
                wraps=threading,
            ) as mock_threading_mod,
            patch.object(usage_lib, "_is_reporting_rank", return_value=True),
        ):
            mock_threading_mod.Thread = MagicMock(side_effect=counting_thread)
            mock_threading_mod.Lock = threading.Lock
            mock_threading_mod.Event = threading.Event

            barrier = threading.Barrier(10)

            def call_report():
                barrier.wait()
                usage_lib.report_usage()

            pool = [threading.Thread(target=call_report) for _ in range(10)]
            for t in pool:
                t.start()
            for t in pool:
                t.join(timeout=5)

        assert threads_started["count"] == 2


class TestProcessTelemetrySession:
    """Verify local session creation and terminal-event behavior."""

    @staticmethod
    def _reset_session(monkeypatch):
        monkeypatch.setattr(usage_lib, "_SESSION", None)
        monkeypatch.setattr(usage_lib, "_SESSION_DISABLED", False)
        monkeypatch.setattr(usage_lib, "_HEARTBEAT_STOP", threading.Event())
        monkeypatch.setattr(usage_lib, "_REPORTER_STARTED", False)
        monkeypatch.setattr(usage_lib, "_REPORTER_ACTIVE", False)
        usage_lib._NOTIFICATION_SHOWN.set()

    def test_apply_session_config_is_local_only(self, monkeypatch, enable_telemetry):
        """Session creation generates identity without threads or network I/O."""
        self._reset_session(monkeypatch)
        telemetry_config = SimpleNamespace(disabled=False, usage_context="cli_serve")

        with (
            patch.object(usage_lib.threading, "Thread") as thread_cls,
            patch.object(usage_lib, "_send_to_gxt") as send,
        ):
            assert usage_lib.apply_usage_session_config(telemetry_config)

        assert usage_lib._SESSION is not None
        assert len(usage_lib._SESSION.session_id) == 32
        assert usage_lib._SESSION.usage_context == "cli_serve"
        thread_cls.assert_not_called()
        send.assert_not_called()

    def test_apply_session_config_does_not_publish_partial_session(
        self, monkeypatch, enable_telemetry
    ):
        """A failed exit-hook registration cannot expose a partial session."""
        monkeypatch.setattr(usage_lib, "_PROCESS_EXIT_HOOK_REGISTERED", False)

        with patch.object(
            usage_lib.atexit,
            "register",
            side_effect=RuntimeError("registration failed"),
        ):
            assert not usage_lib.apply_usage_session_config()

        assert usage_lib._SESSION is None
        assert not usage_lib._PROCESS_EXIT_HOOK_REGISTERED

    def test_initial_report_slot_can_be_claimed_once(self, enable_telemetry):
        """Concurrent reporter starts cannot create two initial events."""
        assert usage_lib.apply_usage_session_config()

        assert usage_lib._SESSION.claim_initial()
        assert not usage_lib._SESSION.claim_initial()

    def test_counter_transitions_for_multiple_llms(self, enable_telemetry):
        """Sequential lifecycle calls expose overlap and final active state."""
        assert usage_lib.record_llm_initialization_attempt()
        assert usage_lib.record_llm_initialized()
        assert usage_lib.record_llm_initialization_attempt()
        assert usage_lib.record_llm_initialized()

        snapshot = usage_lib._SESSION.snapshot()
        assert snapshot["llmInitializationAttempts"] == 2
        assert snapshot["llmInstancesCreated"] == 2
        assert snapshot["activeLlmInstances"] == 2
        assert snapshot["maxConcurrentLlmInstances"] == 2

        usage_lib.record_llm_shutdown()
        usage_lib.record_llm_shutdown()
        assert usage_lib._SESSION.snapshot()["activeLlmInstances"] == 0

    def test_initialization_failure_updates_only_failure_counter(self, enable_telemetry):
        """A failed constructor attempt does not create an active instance."""
        assert usage_lib.record_llm_initialization_attempt()
        usage_lib.record_llm_initialization_failure()

        snapshot = usage_lib._SESSION.snapshot()
        assert snapshot["llmInitializationAttempts"] == 1
        assert snapshot["llmInitializationFailures"] == 1
        assert snapshot["llmInstancesCreated"] == 0
        assert snapshot["activeLlmInstances"] == 0

    def test_monotonic_counters_saturate_at_uint32(self, enable_telemetry):
        """Cumulative counters never exceed the SMS PositiveInt bound."""
        assert usage_lib.apply_usage_session_config()
        usage_lib._SESSION.llm_initialization_attempts = usage_lib.schema._UINT32_MAX

        assert usage_lib._SESSION.record_llm_initialization_attempt()
        snapshot = usage_lib._SESSION.snapshot()
        assert snapshot["llmInitializationAttempts"] == usage_lib.schema._UINT32_MAX

    def test_session_resets_when_process_id_changes(self, enable_telemetry):
        """A forked child cannot reuse its parent's session identity or locks."""
        assert usage_lib.apply_usage_session_config()
        parent = usage_lib._SESSION
        usage_lib._PROCESS_PID -= 1

        assert usage_lib.apply_usage_session_config()
        child = usage_lib._SESSION
        assert child.session_id != parent.session_id
        assert child.owner_pid == os.getpid()
        assert child.terminal_thread is None
        assert child.terminal_payload is None
        assert child.terminal_ready is not parent.terminal_ready
        assert child.terminal_completion is not parent.terminal_completion

    def test_invalid_disabled_value_fails_closed(self, monkeypatch, enable_telemetry):
        """An unvalidated opt-out value cannot accidentally enable telemetry."""
        self._reset_session(monkeypatch)

        assert not usage_lib.apply_usage_session_config({"disabled": "false"})
        assert usage_lib._SESSION is None

    def test_unvalidated_enabled_dict_fails_closed(self, enable_telemetry):
        """Raw config dictionaries cannot opt in to early failure reporting."""
        assert not usage_lib.apply_usage_session_config({"disabled": False})
        assert usage_lib._SESSION is None

    def test_late_config_opt_out_deactivates_early_session(self, enable_telemetry):
        """A parsed config opt-out overrides an earlier CLI-only decision."""
        assert usage_lib.apply_usage_session_config(default_usage_context="cli_serve")
        stale_session = usage_lib._SESSION

        assert not usage_lib.apply_usage_session_config({"disabled": True})
        assert usage_lib._SESSION is None
        assert usage_lib._HEARTBEAT_STOP.is_set()
        assert not stale_session.claim_initial()
        assert (
            stale_session.claim_terminal(usage_lib.TerminalOutcome(termination_kind="unknown"))
            is None
        )

    def test_explicit_opt_out_remains_sticky_after_fork_reset(self, enable_telemetry):
        """Resetting inherited locks cannot discard an explicit user opt-out."""
        assert usage_lib.apply_usage_session_config()
        assert not usage_lib.apply_usage_session_config({"disabled": True})
        usage_lib._PROCESS_PID -= 1

        assert not usage_lib.apply_usage_session_config()
        assert usage_lib._SESSION is None

    def test_rank_transition_keeps_local_session_but_skips_emission(self, enable_telemetry):
        """Early global rank selection cannot suppress a later subgroup rank 0."""
        with patch.object(usage_lib, "_is_reporting_rank", return_value=True):
            assert usage_lib.apply_usage_session_config()

        with (
            patch.object(usage_lib, "_is_reporting_rank", return_value=False),
            patch("tensorrt_llm.usage.usage_lib.threading.Thread") as thread_cls,
        ):
            assert usage_lib.apply_usage_session_config()
            usage_lib.report_usage()

        assert usage_lib._SESSION is not None
        assert not usage_lib._HEARTBEAT_STOP.is_set()
        thread_cls.assert_not_called()

    def test_nonreporting_rank_does_not_claim_terminal_slot(self, enable_telemetry):
        """A later subgroup rank 0 can still emit the process terminal event."""
        assert usage_lib.apply_usage_session_config()

        with patch.object(usage_lib, "_is_reporting_rank", return_value=False):
            assert not usage_lib.report_exit(
                usage_lib.TerminalOutcome(
                    termination_kind="exception",
                    exit_code_known=True,
                    exit_code=1,
                )
            )

        sent = []
        with (
            patch.object(usage_lib, "_is_reporting_rank", return_value=True),
            patch.object(usage_lib, "_send_to_gxt", side_effect=sent.append),
        ):
            assert usage_lib.report_exit(
                usage_lib.TerminalOutcome(
                    termination_kind="exception",
                    exit_code_known=True,
                    exit_code=1,
                )
            )

        assert len(sent) == 1

    def test_first_termination_observation_is_preserved(self, enable_telemetry):
        """A later shutdown symptom cannot replace the original failure cause."""
        assert usage_lib.apply_usage_session_config()
        usage_lib.record_termination_observation(
            usage_lib.TerminalOutcome(
                termination_kind="worker_failure",
                component="engine_worker",
                reporting_source="executor_proxy",
                exit_code_known=True,
                exit_code=137,
                signal_number=9,
            ),
            lifecycle_phase="serving",
        )
        usage_lib.record_termination_observation(
            usage_lib.TerminalOutcome(
                termination_kind="signal",
                component="server",
            ),
            lifecycle_phase="unknown",
        )

        session = usage_lib._get_session()
        assert session is not None
        terminal = session.claim_terminal(
            usage_lib.TerminalOutcome(
                termination_kind="signal",
                component="server",
                exit_code_known=True,
                exit_code=130,
                signal_number=2,
            )
        )
        assert terminal is not None
        snapshot, outcome = terminal
        assert snapshot["lifecyclePhase"] == "serving"
        assert outcome == usage_lib.TerminalOutcome(
            termination_kind="worker_failure",
            component="engine_worker",
            reporting_source="executor_proxy",
            exit_code_known=True,
            exit_code=137,
            signal_number=9,
        )

    def test_terminal_observer_does_not_create_a_missing_session(self, enable_telemetry):
        """Late observers cannot bypass an earlier opt-out or rank decision."""
        assert not usage_lib.report_exit(
            usage_lib.TerminalOutcome(
                termination_kind="exception",
                component="server",
                exit_code_known=True,
                exit_code=1,
            ),
            lifecycle_phase="serving",
        )
        assert usage_lib._SESSION is None

    def test_terminal_event_uses_shared_session_id(self, monkeypatch, enable_telemetry):
        """Initial and terminal payloads can be joined by sessionId."""
        self._reset_session(monkeypatch)
        telemetry_config = SimpleNamespace(disabled=False, usage_context="cli_serve")
        assert usage_lib.apply_usage_session_config(telemetry_config)
        session_id = usage_lib._SESSION.session_id
        monkeypatch.setattr(usage_lib, "_TERMINAL_FLUSH_TIMEOUT", 0)

        mock_thread = MagicMock()
        with patch.object(usage_lib.threading, "Thread", return_value=mock_thread) as thread_cls:
            assert usage_lib.report_exit(
                usage_lib.TerminalOutcome(
                    termination_kind="signal",
                    component="server",
                    exit_code_known=True,
                    exit_code=130,
                    signal_number=2,
                ),
                lifecycle_phase="serving",
                telemetry_config=telemetry_config,
            )

        (session,) = thread_cls.call_args.kwargs["args"]
        payload = session.terminal_payload.payload
        event = payload["events"][0]
        assert payload["sessionId"] == session_id
        assert event["name"] == "trtllm_exit_report"
        assert event["parameters"]["ingressPoint"] == "cli_serve"
        assert event["parameters"]["exitCode"] == 130

    @pytest.mark.parametrize("valid_id", [False, True])
    def test_terminal_event_contains_correlation_and_counter_snapshot(
        self, monkeypatch, enable_telemetry, valid_id
    ):
        """Terminal-only sessions carry enough state for independent analysis."""
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "ctx0")
        deployment_id = usage_lib.uuid.uuid4()
        monkeypatch.setenv(
            "TRTLLM_DISAGG_DEPLOYMENT_ID",
            str(deployment_id) if valid_id else "/home/alice/deployment",
        )
        assert usage_lib.record_llm_initialization_attempt(default_usage_context="cli_serve")
        usage_lib.record_llm_initialization_failure()

        sent = []
        with patch.object(usage_lib, "_send_to_gxt", side_effect=sent.append):
            assert usage_lib.report_exit(
                usage_lib.TerminalOutcome(
                    termination_kind="exception",
                    component="disagg_worker",
                    exit_code_known=True,
                    exit_code=1,
                ),
                lifecycle_phase="model_initialization",
            )

        params = sent[0]["events"][0]["parameters"]
        assert params["deploymentId"] == (deployment_id.hex if valid_id else "")
        assert "/home/alice/deployment" not in json.dumps(sent)
        assert params["disaggRole"] == "ctx0"
        assert params["llmInitializationAttempts"] == 1
        assert params["llmInitializationFailures"] == 1
        assert params["llmInstancesCreated"] == 0

    def test_unknown_exit_code_uses_zero_sentinel(self, enable_telemetry):
        """Unknown exit status cannot leak a guessed or stale numeric code."""
        assert usage_lib.apply_usage_session_config()
        sent = []

        with patch.object(usage_lib, "_send_to_gxt", side_effect=sent.append):
            assert usage_lib.report_exit(
                usage_lib.TerminalOutcome(
                    termination_kind="unknown",
                    exit_code_known=False,
                    exit_code=137,
                )
            )

        params = sent[0]["events"][0]["parameters"]
        assert params["exitCodeKnown"] is False
        assert params["exitCode"] == 0

    def test_repeated_terminal_calls_send_once(self, monkeypatch, enable_telemetry):
        """The first terminal caller wins and later calls are no-ops."""
        self._reset_session(monkeypatch)
        telemetry_config = SimpleNamespace(disabled=False, usage_context="llm_class")
        assert usage_lib.apply_usage_session_config(telemetry_config)
        sent = []

        with patch.object(usage_lib, "_send_to_gxt", side_effect=sent.append):
            first = usage_lib.report_exit(
                usage_lib.TerminalOutcome(
                    termination_kind="clean",
                    component="llm",
                    exit_code_known=False,
                ),
                lifecycle_phase="serving",
                telemetry_config=telemetry_config,
            )
            second = usage_lib.report_exit(
                usage_lib.TerminalOutcome(
                    termination_kind="exception",
                    component="llm",
                    exit_code_known=False,
                ),
                lifecycle_phase="serving",
                telemetry_config=telemetry_config,
            )

        assert first is True
        assert second is False
        assert len(sent) == 1
        assert sent[0]["events"][0]["parameters"]["terminationKind"] == "clean"

    def test_terminal_claim_survives_sender_thread_failure(self, enable_telemetry):
        """Delivery setup failure cannot reopen the terminal-event slot."""
        assert usage_lib.apply_usage_session_config()

        with patch.object(usage_lib.threading, "Thread", side_effect=RuntimeError("no threads")):
            assert usage_lib.report_exit(
                usage_lib.TerminalOutcome(
                    termination_kind="exception",
                    exit_code_known=True,
                    exit_code=1,
                )
            )

        assert not usage_lib.report_exit(
            usage_lib.TerminalOutcome(
                termination_kind="clean",
                exit_code_known=True,
            )
        )

    def test_terminal_prestart_failure_does_not_prevent_heartbeats(self, enable_telemetry):
        """Normal reporting survives a failed exit-sender start; exit can retry later."""
        background = MagicMock()
        with patch.object(
            usage_lib.threading, "Thread", side_effect=[RuntimeError("no thread"), background]
        ):
            usage_lib.report_usage()
        background.start.assert_called_once()
        assert usage_lib._SESSION.terminal_thread is None
        with patch.object(usage_lib, "_send_to_gxt") as send:
            assert usage_lib.report_exit(usage_lib.TerminalOutcome(termination_kind="unknown"))
            send.assert_called_once()
        # Terminal sender thread must be fully joined before report_exit returns
        # so pytest-threadleak never observes a lingering daemon thread.
        session = usage_lib._SESSION
        assert session is not None
        assert isinstance(session.terminal_thread, threading.Thread)
        assert not session.terminal_thread.is_alive()

    def test_report_exit_joins_terminal_thread_after_completion(
        self, monkeypatch, enable_telemetry
    ):
        """report_exit must wait for the sender thread to exit even after completion is signaled."""
        self._reset_session(monkeypatch)
        assert usage_lib.apply_usage_session_config(default_usage_context="llm_class")
        completion_signaled = threading.Event()
        join_entered = threading.Event()
        release_exit = threading.Event()
        real_sender = usage_lib._terminal_sender
        real_join = threading.Thread.join

        def held_sender(session):
            real_sender(session)
            completion_signaled.set()
            release_exit.wait(timeout=5)

        def tracked_join(self, timeout=None):
            if self.name == "trtllm-usage-terminal":
                join_entered.set()
            return real_join(self, timeout=timeout)

        monkeypatch.setattr(usage_lib, "_terminal_sender", held_sender)
        monkeypatch.setattr(usage_lib, "_send_to_gxt", lambda _payload: None)
        monkeypatch.setattr(threading.Thread, "join", tracked_join)

        exit_returned = threading.Event()

        def call_exit():
            assert usage_lib.report_exit(usage_lib.TerminalOutcome(termination_kind="unknown"))
            exit_returned.set()

        caller = threading.Thread(target=call_exit)
        caller.start()
        try:
            assert completion_signaled.wait(timeout=2)
            # Without terminal_thread.join(), report_exit returns immediately
            # without entering join(). Waiting on join_entered proves report_exit
            # blocks on the real join rather than relying on a sleep window.
            assert join_entered.wait(timeout=2)
            assert not exit_returned.is_set()
        finally:
            release_exit.set()
            caller.join(timeout=5)
        assert exit_returned.is_set()
        session = usage_lib._SESSION
        assert session is not None
        assert isinstance(session.terminal_thread, threading.Thread)
        assert not session.terminal_thread.is_alive()

    def test_report_exit_bounds_terminal_thread_join_by_remaining_deadline(
        self, monkeypatch, enable_telemetry
    ):
        """report_exit passes only remaining flush budget to join() and returns on expiry."""
        self._reset_session(monkeypatch)
        monkeypatch.setattr(usage_lib, "_TERMINAL_FLUSH_TIMEOUT", 1.0)
        assert usage_lib.apply_usage_session_config(default_usage_context="llm_class")

        now = [100.0]
        join_timeouts: list[float | None] = []
        release_exit = threading.Event()
        real_sender = usage_lib._terminal_sender
        real_join = threading.Thread.join

        def held_sender(session):
            real_sender(session)
            release_exit.wait(timeout=5)

        def fake_send(_payload):
            # Advance controlled clock strictly before terminal_completion.set().
            now[0] = 100.98

        def tracked_join(self, timeout=None):
            if self.name == "trtllm-usage-terminal":
                join_timeouts.append(timeout)
            return real_join(self, timeout=timeout)

        monkeypatch.setattr(usage_lib.time, "monotonic", lambda: now[0])
        monkeypatch.setattr(usage_lib, "_terminal_sender", held_sender)
        monkeypatch.setattr(usage_lib, "_send_to_gxt", fake_send)
        monkeypatch.setattr(threading.Thread, "join", tracked_join)

        try:
            assert usage_lib.report_exit(usage_lib.TerminalOutcome(termination_kind="unknown"))
            session = usage_lib._SESSION
            assert session is not None
            assert isinstance(session.terminal_thread, threading.Thread)
            assert session.terminal_thread.is_alive()
            assert len(join_timeouts) == 1
            assert join_timeouts[0] == pytest.approx(0.02, abs=1e-6)
        finally:
            release_exit.set()
            session = usage_lib._SESSION
            if session is not None and isinstance(session.terminal_thread, threading.Thread):
                real_join(session.terminal_thread, timeout=5)
                assert not session.terminal_thread.is_alive()

    def test_terminal_wait_is_bounded(self, monkeypatch, enable_telemetry):
        """A blocked network send cannot hold shutdown past the configured bound."""
        self._reset_session(monkeypatch)
        monkeypatch.setattr(usage_lib, "_TERMINAL_FLUSH_TIMEOUT", 0.01)
        assert usage_lib.apply_usage_session_config(default_usage_context="llm_class")
        release_send = threading.Event()
        terminal_threads = []
        real_thread = threading.Thread

        def blocking_send(payload):
            del payload
            release_send.wait(timeout=1)

        def track_thread(*args, **kwargs):
            thread = real_thread(*args, **kwargs)
            if thread.name == "trtllm-usage-terminal":
                terminal_threads.append(thread)
            return thread

        started = time.monotonic()
        with (
            patch.object(usage_lib, "_send_to_gxt", side_effect=blocking_send),
            patch.object(usage_lib.threading, "Thread", side_effect=track_thread),
        ):
            assert usage_lib.report_exit(
                usage_lib.TerminalOutcome(
                    termination_kind="exception",
                    component="llm",
                    exit_code_known=True,
                    exit_code=1,
                ),
                lifecycle_phase="model_initialization",
                default_usage_context="llm_class",
            )
        elapsed = time.monotonic() - started
        release_send.set()
        assert len(terminal_threads) == 1
        terminal_threads[0].join(timeout=1)

        assert elapsed < 0.2
        assert not terminal_threads[0].is_alive()

    @pytest.mark.parametrize("reporter_state", ["initial", "heartbeat", "finished"])
    def test_atexit_delivery_is_independent_of_reporter(self, reporter_state, enable_telemetry):
        """Real interpreter shutdown uses the existing exit worker, even after heartbeats end."""
        script = r"""
import json
import os
import sys
import threading
import types

package = types.ModuleType("tensorrt_llm")
package.__path__ = [sys.argv[1]]
sys.modules["tensorrt_llm"] = package
from tensorrt_llm.usage import usage_lib

state = sys.argv[2]
ready = threading.Event()
blocked = threading.Event()
usage_lib._is_reporting_rank = lambda: True
usage_lib._OPT_OUT_FILE = None
usage_lib._get_heartbeat_interval = lambda: 0.001
usage_lib._collect_gpu_info = lambda: {}

def send(payload):
    name = payload["events"][0]["name"]
    if name == "trtllm_exit_report":
        print(json.dumps(payload), flush=True)
    elif name == {"initial": "trtllm_initial_report", "heartbeat": "trtllm_heartbeat"}.get(state):
        ready.set()
        blocked.wait(30)

usage_lib._send_to_gxt = send
usage_lib.report_usage()
if state == "finished":
    usage_lib._HEARTBEAT_STOP.set()
    for thread in threading.enumerate():
        if thread.name == "trtllm-usage-stats":
            thread.join(5)
            assert not thread.is_alive()
else:
    assert ready.wait(5)
# No explicit report_exit: exercise the registered process-exit callback.
"""
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(Path(usage_lib.__file__).parents[1]),
                reporter_state,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert child.returncode == 0, child.stderr
        payloads = [json.loads(line) for line in child.stdout.splitlines() if line.startswith("{")]
        assert len(payloads) == 1, child.stderr
        assert payloads[0]["events"][0]["name"] == "trtllm_exit_report"

    @pytest.mark.parametrize("blocked_event", ["trtllm_initial_report", "trtllm_heartbeat"])
    def test_terminal_bypasses_blocked_reporter(self, monkeypatch, enable_telemetry, blocked_event):
        """A prestarted exit sender works even when the other transport is blocked."""
        self._reset_session(monkeypatch)
        monkeypatch.setattr(usage_lib, "_get_heartbeat_interval", lambda: 0.001)
        blocked = threading.Event()
        release = threading.Event()
        sent = []

        def send(payload):
            if payload["events"][0]["name"] == blocked_event:
                blocked.set()
                release.wait(timeout=5)
            sent.append(payload)

        with patch.object(usage_lib, "_send_to_gxt", side_effect=send):
            usage_lib.report_usage()
            reporters = [t for t in threading.enumerate() if t.name == "trtllm-usage-stats"]
            try:
                assert blocked.wait(timeout=2)
                with patch.object(
                    usage_lib.threading, "Thread", side_effect=RuntimeError("interpreter shutdown")
                ):
                    assert usage_lib.report_exit(
                        usage_lib.TerminalOutcome(termination_kind="unknown")
                    )
                assert usage_lib._SESSION.terminal_completion.wait(timeout=2)
                assert sent[-1]["events"][0]["name"] == "trtllm_exit_report"
                assert not release.is_set()
            finally:
                release.set()
                for reporter in reporters:
                    reporter.join(timeout=2)
                    assert not reporter.is_alive()

    def test_opt_out_cancels_queued_terminal_and_releases_waiter(
        self, monkeypatch, enable_telemetry
    ):
        """Opt-out between publication and transport suppresses the exit payload."""
        self._reset_session(monkeypatch)
        assert usage_lib.apply_usage_session_config()
        session = usage_lib._SESSION
        ready = threading.Event()
        release = threading.Event()
        original_send = usage_lib._send_if_session_active

        def delayed_send(*args):
            ready.set()
            release.wait(timeout=5)
            return original_send(*args)

        monkeypatch.setattr(usage_lib, "_TERMINAL_FLUSH_TIMEOUT", 0)
        with (
            patch.object(usage_lib, "_send_if_session_active", side_effect=delayed_send),
            patch.object(usage_lib, "_send_to_gxt") as send,
        ):
            try:
                assert usage_lib.report_exit(
                    usage_lib.TerminalOutcome(termination_kind="exception", exit_code=1)
                )
                assert ready.wait(timeout=2)
                usage_lib._deactivate_usage_session()
                assert session.terminal_completion.is_set()
            finally:
                release.set()
                session.terminal_thread.join(timeout=2)
                assert not session.terminal_thread.is_alive()
            send.assert_not_called()

    def test_concurrent_terminal_calls_send_once(self, monkeypatch, enable_telemetry):
        """Racing shutdown paths still produce one terminal event."""
        self._reset_session(monkeypatch)
        assert usage_lib.apply_usage_session_config(default_usage_context="cli_serve")
        sent = []
        sent_lock = threading.Lock()
        barrier = threading.Barrier(10)
        results = []

        def capture_send(payload):
            with sent_lock:
                sent.append(payload)

        def call_report_exit():
            barrier.wait()
            result = usage_lib.report_exit(
                usage_lib.TerminalOutcome(
                    termination_kind="exception",
                    component="server",
                    exit_code_known=True,
                    exit_code=1,
                ),
                lifecycle_phase="serving",
                default_usage_context="cli_serve",
            )
            with sent_lock:
                results.append(result)

        with patch.object(usage_lib, "_send_to_gxt", side_effect=capture_send):
            callers = [threading.Thread(target=call_report_exit) for _ in range(10)]
            for caller in callers:
                caller.start()
            for caller in callers:
                caller.join(timeout=2)

        assert results.count(True) == 1
        assert len(sent) == 1


# ---------------------------------------------------------------------------
# Startup failure category and local consecutive failure count
# ---------------------------------------------------------------------------


def _restart_process() -> None:
    """Drop the session as a process exit would; the launch key stays the same."""
    usage_lib._HEARTBEAT_STOP.set()
    session = usage_lib._SESSION
    if session is not None and isinstance(session.terminal_thread, threading.Thread):
        session.terminal_thread.join(timeout=2)
    usage_lib._SESSION = None
    usage_lib._SESSION_DISABLED = False
    usage_lib._REPORTER_STARTED = False
    usage_lib._REPORTER_ACTIVE = False
    usage_lib._HEARTBEAT_STOP = threading.Event()


class TestStartupFailureReporting:
    """errorCategory, priorStartupFailures and startupStateStatus on the wire."""

    @pytest.fixture
    def consults(self, monkeypatch):
        """Record every state-file action while keeping the real behavior."""
        actions = []
        real_consult = usage_lib.startup_state.consult

        def spy(key, action, **kwargs):
            actions.append(action)
            return real_consult(key, action, **kwargs)

        monkeypatch.setattr(usage_lib.startup_state, "consult", spy)
        return actions

    @staticmethod
    def _report_exit(outcome, lifecycle_phase=None):
        sent = []
        with patch.object(usage_lib, "_send_to_gxt", side_effect=sent.append):
            usage_lib.report_exit(outcome, lifecycle_phase=lifecycle_phase)
        return sent

    @staticmethod
    def _failed_start(category="resource", kind="exception"):
        """One process whose LLM constructor failed; returns the exit parameters."""
        assert usage_lib.record_llm_initialization_attempt(default_usage_context="cli_serve")
        usage_lib.record_llm_initialization_failure(category)
        sent = TestStartupFailureReporting._report_exit(
            usage_lib.TerminalOutcome(kind, exit_code_known=True, exit_code=1)
        )
        _restart_process()
        return sent[0]["events"][-1]["parameters"]

    @pytest.mark.parametrize(
        "kind,phase,source,failures,created,action,category",
        [
            ("exception", "model_initialization", "self", 1, 0, "increment", "resource"),
            ("exception", "config_validation", "self", 0, 0, "increment", "other"),
            ("exception", "cli_parsing", "self", 0, 0, "increment", "other"),
            ("worker_failure", "config_validation", "supervisor", 0, 0, "increment", ""),
            ("timeout", "model_initialization", "self", 0, 0, "read", ""),
            ("unknown", "model_initialization", "self", 1, 0, "increment", "resource"),
            ("unknown", "model_initialization", "self", 0, 0, "read", ""),
            ("signal", "model_initialization", "self", 1, 0, "read", ""),
            ("clean", "model_initialization", "self", 1, 0, "read", ""),
            ("exception", "unknown", "self", 0, 0, "read", ""),
            ("exception", "serving", "self", 0, 0, "reset", ""),
            ("signal", "serving", "self", 0, 1, "reset", ""),
            ("exception", "model_initialization", "self", 1, 1, "reset", ""),
        ],
    )
    def test_exit_rules(
        self, enable_telemetry, consults, kind, phase, source, failures, created, action, category
    ):
        assert usage_lib.apply_usage_session_config(default_usage_context="cli_serve")
        if failures or created:
            assert usage_lib.record_llm_initialization_attempt()
        if failures:
            usage_lib.record_llm_initialization_failure("resource")
        if created:
            assert usage_lib.record_llm_initialization_attempt()
            assert usage_lib.record_llm_initialized()
        outcome = usage_lib.TerminalOutcome(kind, reporting_source=source)

        sent = self._report_exit(outcome, lifecycle_phase=phase)

        params = sent[0]["events"][-1]["parameters"]
        assert consults == [action]
        assert params["errorCategory"] == category
        assert params["priorStartupFailures"] == 0
        assert params["startupStateStatus"] == "new"

    def test_restart_loop_reports_buckets_until_success(self, enable_telemetry):
        reports = [self._failed_start() for _ in range(5)]
        assert [p["priorStartupFailures"] for p in reports] == [0, 1, 2, 3, 3]
        assert [p["startupStateStatus"] for p in reports] == ["new"] + ["persisted"] * 4
        assert {p["errorCategory"] for p in reports} == {"resource"}

        assert usage_lib.record_llm_initialization_attempt()
        assert usage_lib.record_llm_initialized()
        sent = self._report_exit(usage_lib.TerminalOutcome("signal", signal_number=2))
        params = sent[0]["events"][-1]["parameters"]
        assert (params["priorStartupFailures"], params["startupStateStatus"]) == (3, "persisted")
        assert params["errorCategory"] == ""
        _restart_process()

        assert self._failed_start()["priorStartupFailures"] == 0

    def test_background_reporter_resets_once_per_process(
        self, enable_telemetry, consults, isolated_startup_state_dir
    ):
        for _ in range(2):
            self._failed_start()
        assert usage_lib.record_llm_initialization_attempt()
        assert usage_lib.record_llm_initialized()

        sent = []
        stop_event = threading.Event()
        stop_event.set()
        with (
            patch.object(usage_lib, "_send_to_gxt", side_effect=sent.append),
            patch.object(usage_lib, "_HEARTBEAT_STOP", stop_event),
        ):
            usage_lib._background_reporter(None, None, "cli_serve")
        initial = sent[0]["events"][0]["parameters"]
        assert (initial["priorStartupFailures"], initial["startupStateStatus"]) == (2, "persisted")
        (state_file,) = isolated_startup_state_dir.iterdir()
        assert json.loads(state_file.read_text())["streak"] == 0

        sent = self._report_exit(usage_lib.TerminalOutcome("exception"), "serving")
        params = sent[0]["events"][-1]["parameters"]
        assert (params["priorStartupFailures"], params["startupStateStatus"]) == (2, "persisted")
        assert consults == ["increment", "increment", "reset"]

    def test_partial_initial_report_carries_the_same_state(self, enable_telemetry):
        self._failed_start()
        usage_lib._mark_llm_startup()
        assert usage_lib.record_llm_initialization_attempt()
        usage_lib.record_llm_initialization_failure("model_load")

        sent = self._report_exit(usage_lib.TerminalOutcome("exception", exit_code_known=True))
        initial, terminal = (event["parameters"] for event in sent[0]["events"])
        assert terminal["errorCategory"] == "model_load"
        for params in (initial, terminal):
            assert (params["priorStartupFailures"], params["startupStateStatus"]) == (
                1,
                "persisted",
            )
        assert "errorCategory" not in initial

    def test_category_recording_rules(self, enable_telemetry):
        assert usage_lib.record_llm_initialization_attempt()
        usage_lib.record_llm_initialization_failure("not-a-category")
        assert usage_lib._SESSION.snapshot()["errorCategory"] == "other"
        usage_lib.record_llm_initialization_failure("resource")
        usage_lib.record_startup_error_category("config_input")
        assert usage_lib._SESSION.snapshot()["errorCategory"] == "resource"

        assert usage_lib.record_llm_initialization_attempt()
        assert usage_lib.record_llm_initialized()
        assert usage_lib._SESSION.snapshot()["errorCategory"] == ""
        usage_lib.record_startup_error_category("config_input")
        assert usage_lib._SESSION.snapshot()["errorCategory"] == ""

    def test_boundary_category_fills_an_empty_slot(self, enable_telemetry):
        assert usage_lib.apply_usage_session_config(lifecycle_phase="config_validation")
        usage_lib.record_startup_error_category("config_input")
        sent = self._report_exit(usage_lib.TerminalOutcome("exception", exit_code_known=True))
        assert sent[0]["events"][-1]["parameters"]["errorCategory"] == "config_input"

    def test_visual_gen_session_reports_sentinels_without_file_access(
        self, enable_telemetry, consults, isolated_startup_state_dir
    ):
        assert usage_lib.apply_usage_session_config(lifecycle_phase="config_validation")
        usage_lib._mark_visual_gen()
        usage_lib.record_startup_error_category("resource")

        sent = self._report_exit(usage_lib.TerminalOutcome("exception", exit_code_known=True))

        params = sent[0]["events"][-1]["parameters"]
        assert params["errorCategory"] == ""
        assert (params["priorStartupFailures"], params["startupStateStatus"]) == (0, "")
        assert consults == []
        assert not isolated_startup_state_dir.exists()

    def test_help_probe_and_non_reporting_rank_touch_no_file(
        self, enable_telemetry, consults, isolated_startup_state_dir
    ):
        assert usage_lib.apply_usage_session_config(lifecycle_phase="cli_parsing")
        assert self._report_exit(usage_lib.TerminalOutcome("clean", exit_code_known=True)) == []
        _restart_process()

        assert usage_lib.apply_usage_session_config(lifecycle_phase="config_validation")
        with patch.object(usage_lib, "_is_reporting_rank", return_value=False):
            assert self._report_exit(usage_lib.TerminalOutcome("exception")) == []

        assert consults == []
        assert not isolated_startup_state_dir.exists()

    @pytest.mark.parametrize("opt_out", ["env", "config", "ci"])
    def test_opt_out_touches_no_file(
        self, monkeypatch, enable_telemetry, consults, isolated_startup_state_dir, opt_out
    ):
        assert usage_lib.record_llm_initialization_attempt()
        usage_lib.record_llm_initialization_failure("resource")
        telemetry_config = None
        if opt_out == "env":
            monkeypatch.setenv("TRTLLM_NO_USAGE_STATS", "1")
        elif opt_out == "config":
            telemetry_config = SimpleNamespace(disabled=True, usage_context="cli_serve")
        else:
            monkeypatch.delenv("TRTLLM_USAGE_FORCE_ENABLED")
            monkeypatch.setenv("CI", "true")

        sent = []
        with patch.object(usage_lib, "_send_to_gxt", side_effect=sent.append):
            assert not usage_lib.report_exit(
                usage_lib.TerminalOutcome("exception"), telemetry_config=telemetry_config
            )
            usage_lib.report_usage(telemetry_config=telemetry_config)
            usage_lib._report_process_exit()

        assert sent == []
        assert consults == []
        assert not isolated_startup_state_dir.exists()

    @pytest.mark.parametrize("hook", ["_collect_system_info", "_event_snapshot"])
    def test_late_opt_out_in_reporter_touches_no_file(
        self, monkeypatch, enable_telemetry, consults, isolated_startup_state_dir, hook
    ):
        """Opt-out before ("read") or after ("reset") the reporter's snapshot."""
        assert usage_lib.record_llm_initialization_attempt(default_usage_context="cli_serve")
        assert usage_lib.record_llm_initialized()
        original = getattr(usage_lib, hook)

        def opt_out_after(*args, **kwargs):
            result = original(*args, **kwargs)
            usage_lib._deactivate_usage_session()
            return result

        monkeypatch.setattr(usage_lib, hook, opt_out_after)
        with patch.object(usage_lib, "_send_to_gxt") as send:
            usage_lib._background_reporter(None, None, "cli_serve")

        send.assert_not_called()
        assert consults == []
        assert not isolated_startup_state_dir.exists()

    def test_late_opt_out_on_exit_path_touches_no_file(
        self, monkeypatch, enable_telemetry, consults, isolated_startup_state_dir
    ):
        assert usage_lib.record_llm_initialization_attempt(default_usage_context="cli_serve")
        usage_lib.record_llm_initialization_failure("resource")
        session = usage_lib._SESSION
        original_claim = session.claim_terminal

        def claim_then_opt_out(*args, **kwargs):
            result = original_claim(*args, **kwargs)
            usage_lib._deactivate_usage_session()
            return result

        monkeypatch.setattr(session, "claim_terminal", claim_then_opt_out)
        assert self._report_exit(usage_lib.TerminalOutcome("exception", exit_code=1)) == []
        assert consults == []
        assert not isolated_startup_state_dir.exists()

    @staticmethod
    def _assert_unavailable_exit(sent, elapsed):
        """The failed start's report went out in time, with the state unavailable."""
        assert elapsed < usage_lib._TERMINAL_FLUSH_TIMEOUT
        initial, terminal = (event["parameters"] for event in sent[0]["events"])
        assert terminal["errorCategory"] == "resource"
        for params in (initial, terminal):
            assert (params["priorStartupFailures"], params["startupStateStatus"]) == (
                0,
                "unavailable",
            )

    @staticmethod
    def _join_state_threads():
        """Wait for the exit path's helper threads once the stalled consult is released."""
        for thread in threading.enumerate():
            if thread.name == "trtllm-usage-state":
                thread.join(timeout=5)
                assert not thread.is_alive()

    def test_exit_does_not_wait_for_stalled_state_io(self, monkeypatch, enable_telemetry):
        monkeypatch.setattr(usage_lib, "bounded_gpu_fields", lambda deadline: {})
        release = threading.Event()
        actions = []

        def stalled_consult(key, action, **kwargs):
            actions.append(action)
            release.wait(timeout=5)
            return 1, "persisted"

        monkeypatch.setattr(usage_lib.startup_state, "consult", stalled_consult)
        assert usage_lib.record_llm_initialization_attempt(default_usage_context="cli_serve")
        usage_lib.record_llm_initialization_failure("resource")
        try:
            started = time.monotonic()
            sent = self._report_exit(usage_lib.TerminalOutcome("exception", exit_code=1))
            elapsed = time.monotonic() - started
        finally:
            release.set()
            self._join_state_threads()

        self._assert_unavailable_exit(sent, elapsed)
        assert actions == ["increment"]

    def test_exit_does_not_wait_for_reporter_holding_state_lock(
        self, monkeypatch, enable_telemetry
    ):
        sent = []
        monkeypatch.setattr(usage_lib, "_send_to_gxt", sent.append)
        entered = threading.Event()
        release = threading.Event()
        actions = []

        def stalled_consult(key, action, **kwargs):
            actions.append(action)
            entered.set()
            release.wait(timeout=5)
            return 1, "persisted"

        monkeypatch.setattr(usage_lib.startup_state, "consult", stalled_consult)
        assert usage_lib.record_llm_initialization_attempt(default_usage_context="cli_serve")
        assert usage_lib.record_llm_initialized()
        reporter = threading.Thread(
            target=usage_lib._background_reporter, args=(None, None, "cli_serve")
        )
        reporter.start()
        try:
            assert entered.wait(timeout=5)
            started = time.monotonic()
            assert usage_lib.report_exit(
                usage_lib.TerminalOutcome("signal", signal_number=2), lifecycle_phase="serving"
            )
            elapsed = time.monotonic() - started
        finally:
            release.set()
            reporter.join(timeout=5)
            self._join_state_threads()

        assert not reporter.is_alive()
        assert actions == ["reset"]
        assert elapsed < usage_lib._TERMINAL_FLUSH_TIMEOUT
        # The reporter stops waiting too, so its initial report may also have gone out.
        events = [event for payload in sent for event in payload["events"]]
        assert "trtllm_exit_report" in [event["name"] for event in events]
        for event in events:
            params = event["parameters"]
            assert (params["priorStartupFailures"], params["startupStateStatus"]) == (
                0,
                "unavailable",
            )

    @pytest.mark.parametrize("stall", ["file_io", "state_lock"])
    def test_initial_report_does_not_wait_for_stalled_state(
        self, monkeypatch, enable_telemetry, stall
    ):
        release = threading.Event()
        actions = []

        def stalled_consult(key, action, **kwargs):
            actions.append(action)
            release.wait(timeout=5)
            return 1, "persisted"

        monkeypatch.setattr(usage_lib.startup_state, "consult", stalled_consult)
        assert usage_lib.record_llm_initialization_attempt(default_usage_context="cli_serve")
        assert usage_lib.record_llm_initialized()
        state_lock = usage_lib._SESSION.startup_state_lock
        if stall == "state_lock":
            state_lock.acquire()
        sent = []
        stop_event = threading.Event()
        stop_event.set()
        try:
            with (
                patch.object(usage_lib, "_send_to_gxt", side_effect=sent.append),
                patch.object(usage_lib, "_HEARTBEAT_STOP", stop_event),
            ):
                usage_lib._background_reporter(None, None, "cli_serve")
        finally:
            if stall == "state_lock":
                state_lock.release()
            release.set()
            self._join_state_threads()

        (payload,) = sent
        initial = payload["events"][0]
        assert initial["name"] == "trtllm_initial_report"
        params = initial["parameters"]
        assert (params["priorStartupFailures"], params["startupStateStatus"]) == (0, "unavailable")
        # The late consult still records the successful start.
        assert actions == ["reset"]

    def test_exit_without_a_state_thread_reports_unavailable(
        self, monkeypatch, enable_telemetry, consults
    ):
        monkeypatch.setattr(usage_lib, "bounded_gpu_fields", lambda deadline: {})
        real_thread = threading.Thread

        def thread(*args, **kwargs):
            if kwargs.get("name") == "trtllm-usage-state":
                raise RuntimeError("can't create new thread at interpreter shutdown")
            return real_thread(*args, **kwargs)

        assert usage_lib.record_llm_initialization_attempt(default_usage_context="cli_serve")
        usage_lib.record_llm_initialization_failure("resource")
        with patch.object(usage_lib.threading, "Thread", side_effect=thread):
            started = time.monotonic()
            sent = self._report_exit(usage_lib.TerminalOutcome("exception", exit_code=1))
            elapsed = time.monotonic() - started

        self._assert_unavailable_exit(sent, elapsed)
        assert consults == []

    def test_heartbeat_has_no_startup_fields(self):
        fields = {f.alias for f in usage_lib.schema.TrtllmHeartbeat.model_fields.values()}
        assert not fields & {"errorCategory", "priorStartupFailures", "startupStateStatus"}

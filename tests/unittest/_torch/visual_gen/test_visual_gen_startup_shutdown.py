# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import signal
from types import SimpleNamespace
from unittest.mock import MagicMock

import click
import pytest

from tensorrt_llm import visual_gen
from tensorrt_llm._torch.visual_gen import executor as executor_module
from tensorrt_llm.commands import serve
from tensorrt_llm.serve.api.visual_gen import server as visual_gen_server

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _disable_external_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(executor_module, "_detect_external_launch", lambda: None)


def test_sigterm_during_visual_gen_startup_exits_with_signal_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_handler = signal.getsignal(signal.SIGTERM)

    def interrupt_startup(*args, **kwargs) -> None:
        del args, kwargs
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)

    monkeypatch.setattr(visual_gen, "VisualGen", interrupt_startup)

    with pytest.raises(SystemExit) as exc_info:
        serve.launch_visual_gen_server("127.0.0.1", 0, "test-model")

    assert exc_info.value.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is original_handler


def test_sigterm_after_visual_gen_startup_shuts_down_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_handler = signal.getsignal(signal.SIGTERM)
    model = MagicMock()
    # The startup record reads the real settings model.
    model.args = visual_gen.VisualGenArgs()

    def interrupt_server_setup(*args, **kwargs) -> None:
        del args, kwargs
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)

    monkeypatch.setattr(visual_gen, "VisualGen", lambda **_: model)
    monkeypatch.setattr(visual_gen_server, "VisualGenServer", interrupt_server_setup)

    with pytest.raises(SystemExit) as exc_info:
        serve.launch_visual_gen_server("127.0.0.1", 0, "test-model")

    assert exc_info.value.code == 128 + signal.SIGTERM
    model.shutdown.assert_called_once_with()
    assert signal.getsignal(signal.SIGTERM) is original_handler


def test_missing_previous_sigterm_handler_restores_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signal_calls = []

    def set_signal_handler(signum, handler):
        signal_calls.append((signum, handler))
        return None

    fake_signal = SimpleNamespace(
        SIGTERM=signal.SIGTERM,
        SIG_DFL=signal.SIG_DFL,
        signal=set_signal_handler,
    )
    monkeypatch.setattr(serve, "signal", fake_signal)

    def fail_startup(*args, **kwargs) -> None:
        del args, kwargs
        raise RuntimeError("startup failed")

    monkeypatch.setattr(visual_gen, "VisualGen", fail_startup)

    with pytest.raises(RuntimeError, match="startup failed"):
        serve.launch_visual_gen_server("127.0.0.1", 0, "test-model")

    assert signal_calls == [
        (signal.SIGTERM, serve._terminate_visual_gen_startup),
        (signal.SIGTERM, signal.SIG_DFL),
    ]


def test_a_retired_path_response_variable_is_refused_before_the_model_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def load_model(*args, **kwargs) -> None:
        raise AssertionError("the model was loaded")

    monkeypatch.setenv("TRTLLM_DISALLOW_LOCAL_MEDIA_PATH", "1")
    monkeypatch.setattr(visual_gen, "VisualGen", load_model)

    with pytest.raises(ValueError, match="renamed"):
        serve.launch_visual_gen_server("127.0.0.1", 0, "test-model")


def test_a_bad_x264_preset_variable_is_refused_before_the_model_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def load_model(*args, **kwargs) -> None:
        raise AssertionError("the model was loaded")

    monkeypatch.setenv("TRTLLM_VIDEO_ENCODING_X264_PRESET", "ultra-fast")
    monkeypatch.setattr(visual_gen, "VisualGen", load_model)

    with pytest.raises(ValueError, match="not a libx264 preset"):
        serve.launch_visual_gen_server("127.0.0.1", 0, "test-model")


def test_metadata_server_config_is_refused_before_the_model_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def load_model(*args, **kwargs) -> None:
        raise AssertionError("the model was loaded")

    monkeypatch.setattr(visual_gen, "VisualGen", load_model)

    with pytest.raises(ValueError, match="metadata_server_config_file"):
        serve.launch_visual_gen_server(
            "127.0.0.1", 0, "test-model", metadata_server_cfg=SimpleNamespace()
        )


def test_the_media_load_pool_size_reaches_the_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ServerBuilt(Exception):
        pass

    server_kwargs = {}

    def build_server(*args, **kwargs) -> None:
        server_kwargs.update(kwargs)
        raise _ServerBuilt

    model = MagicMock()
    # The startup record reads the real settings model.
    model.args = visual_gen.VisualGenArgs()
    monkeypatch.setattr(visual_gen, "VisualGen", lambda **_: model)
    monkeypatch.setattr(visual_gen_server, "VisualGenServer", build_server)
    info_lines = []
    monkeypatch.setattr(serve.logger, "info", lambda msg, *a, **k: info_lines.append(str(msg)))

    with pytest.raises(_ServerBuilt):
        serve.launch_visual_gen_server("127.0.0.1", 0, "test-model", media_load_workers=3)

    assert server_kwargs["media_load_workers"] == 3
    # The startup writes one settings record.
    assert sum(line.startswith("visual_gen_args: ") for line in info_lines) == 1


def test_streaming_session_config_requires_explicit_opt_in(tmp_path, monkeypatch):
    from tensorrt_llm.visual_gen.streaming_args import StreamingVisualGenArgs

    launch = MagicMock()
    monkeypatch.setattr(serve, "get_is_diffusion_only_model", lambda model: False)
    monkeypatch.setattr(serve, "launch_visual_gen_server", launch)
    path = tmp_path / "session.yaml"
    path.write_text("session_config:\n  delivery_slots: 3\n")
    args = ["serve", "test-model", "--visual_gen_args", str(path)]
    with pytest.raises(click.UsageError, match="--visual_gen_streaming"):
        serve.main(args=args, standalone_mode=False)
    launch.assert_not_called()
    serve.main(args=[*args, "--visual_gen_streaming"], standalone_mode=False)
    launch.assert_called_once()
    assert launch.call_args.kwargs["enable_streaming"]
    config = launch.call_args.kwargs["visual_gen_args"]
    assert isinstance(config, StreamingVisualGenArgs)
    assert config.session_config.delivery_slots == 3


def test_http_only_middleware_rejected_before_streaming_model_load(monkeypatch):
    from starlette.middleware.base import BaseHTTPMiddleware

    engine = MagicMock()
    monkeypatch.setattr(visual_gen, "StreamingVisualGen", engine)
    with pytest.raises(ValueError, match="ASGI"):
        serve.launch_visual_gen_server(
            "127.0.0.1",
            0,
            "test-model",
            enable_streaming=True,
            middleware=[f"{BaseHTTPMiddleware.__module__}.{BaseHTTPMiddleware.__name__}"],
        )
    engine.assert_not_called()


def test_streaming_flag_alone_uses_engine_defaults(monkeypatch):
    launch = MagicMock()
    monkeypatch.setattr(serve, "get_is_diffusion_only_model", lambda model: False)
    monkeypatch.setattr(serve, "launch_visual_gen_server", launch)
    serve.main(args=["serve", "test-model", "--visual_gen_streaming"], standalone_mode=False)
    launch.assert_called_once()
    assert launch.call_args.kwargs["enable_streaming"]
    assert launch.call_args.kwargs["visual_gen_args"] is None


def test_session_config_typo_preserves_yaml_validation_error(tmp_path, monkeypatch):
    from pydantic import ValidationError

    monkeypatch.setattr(serve, "get_is_diffusion_only_model", lambda model: False)
    path = tmp_path / "session.yaml"
    path.write_text("session_configs: {}\n")
    with pytest.raises(ValidationError, match="session_configs"):
        serve.main(
            args=["serve", "test-model", "--visual_gen_args", str(path)], standalone_mode=False
        )


def test_worker_rank_does_not_import_serving_middleware(monkeypatch):
    engine = MagicMock()
    monkeypatch.setattr(visual_gen, "StreamingVisualGen", engine)
    monkeypatch.setattr(executor_module, "_detect_external_launch", lambda: (1, 2))

    serve.launch_visual_gen_server(
        "127.0.0.1",
        0,
        "test-model",
        enable_streaming=True,
        middleware=["missing_frontend_module.Middleware"],
    )

    engine.assert_called_once_with(model="test-model", args=None)


def test_unsupported_streaming_pipeline_shuts_down_before_serving(monkeypatch):
    model = MagicMock()
    model.args = visual_gen.StreamingVisualGenArgs()
    model.executor.supports_sessions = False
    monkeypatch.setattr(visual_gen, "StreamingVisualGen", lambda **_: model)

    with pytest.raises(ValueError, match="does not support streaming sessions"):
        serve.launch_visual_gen_server("127.0.0.1", 0, "test-model", enable_streaming=True)
    model.shutdown.assert_called_once_with()


@pytest.mark.parametrize(
    ("collector", "dynamic", "warn"),
    [(None, True, False), (object(), False, False), (object(), True, True)],
)
def test_streaming_warns_when_batch_collection_is_bypassed(monkeypatch, collector, dynamic, warn):
    from tensorrt_llm._torch.visual_gen import streaming_executor

    def init_client(self, args):
        self._ce_batch_collector = collector
        self.supports_dynamic_batching = dynamic

    monkeypatch.setattr(executor_module.DiffusionRemoteClient, "__init__", init_client)
    warning = MagicMock()
    monkeypatch.setattr(streaming_executor.logger, "warning", warning)
    streaming_executor.StreamingDiffusionRemoteClient(visual_gen.StreamingVisualGenArgs())
    assert warning.called is warn
    if warn:
        assert "batching_config.max_batch_size" in warning.call_args.args[0]

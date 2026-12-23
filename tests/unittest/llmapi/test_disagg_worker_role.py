# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""trtllm-serve forwards an explicit disaggregated server role to MPI workers."""

import ast
import copy
import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import (
    is_fp4_mla_context_only_cache,
)
from tensorrt_llm._torch.configs.deepseek_v41 import (
    disagg_context_decoder_skipping_enabled,
    disagg_context_draft_kv_only_enabled,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    _is_disagg_context_server,
)
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.llmapi.llm import BaseLLM
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

serve = importlib.import_module("tensorrt_llm.commands.serve")
pytestmark = pytest.mark.cpu_only

_ROLE_ENV = "TRTLLM_DISAGG_ROLE"


def _launch_until_configured(monkeypatch: pytest.MonkeyPatch, llm_args: dict, role) -> dict:
    # Stop before binding a socket or constructing a model.
    configure = Mock(side_effect=RuntimeError("configured"))
    monkeypatch.setattr(serve, "_init_multi_frontend_mode", configure)
    with pytest.raises(RuntimeError, match="configured"):
        serve.launch_server("localhost", 8000, llm_args, server_role=role)
    configure.assert_called_once()
    return configure.call_args.args[0]


@pytest.mark.parametrize(
    "role,expected",
    [(ServerRole.CONTEXT, "context"), (ServerRole.GENERATION, "generation")],
)
def test_launch_forwards_role_to_worker_env_overrides(
    monkeypatch: pytest.MonkeyPatch, role: ServerRole, expected: str
) -> None:
    monkeypatch.setenv(_ROLE_ENV, "context")
    llm_args = {
        "backend": "pytorch",
        "model": "dummy",
        "env_overrides": {"KEEP_ME": "1", _ROLE_ENV: "context"},
    }
    snapshot = copy.deepcopy(llm_args)
    effective = _launch_until_configured(monkeypatch, llm_args, role)
    assert effective["env_overrides"] == {"KEEP_ME": "1", _ROLE_ENV: expected}
    assert llm_args == snapshot
    assert effective is not llm_args
    assert effective["env_overrides"] is not llm_args["env_overrides"]


def test_launch_without_role_leaves_worker_env_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    llm_args = {"backend": "pytorch", "model": "dummy"}
    effective = _launch_until_configured(monkeypatch, llm_args, None)
    assert effective == llm_args == {"backend": "pytorch", "model": "dummy"}
    assert effective is not llm_args


@pytest.mark.parametrize(
    "ambient,explicit,expected",
    [
        ("context", None, "context"),
        ("gen0", None, "gen0"),
        ("context", "generation", "generation"),
        ("coordinator", None, None),
        (None, None, None),
    ],
)
def test_llm_forwards_known_worker_role(monkeypatch, ambient, explicit, expected):
    monkeypatch.setenv(_ROLE_ENV, "")
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)
    monkeypatch.setenv("KEEP_ME", "1")
    if ambient is not None:
        monkeypatch.setenv(_ROLE_ENV, ambient)
    overrides = {"KEEP_ME": "1"}
    if explicit is not None:
        overrides[_ROLE_ENV] = explicit
    snapshot = overrides.copy()

    # Inspect the worker arguments before model validation can probe a GPU.
    configure = Mock(side_effect=RuntimeError("configured"))
    monkeypatch.setattr(TorchLlmArgs, "__init__", configure)
    with pytest.raises(RuntimeError, match="configured"):
        BaseLLM("dummy", backend="pytorch", env_overrides=overrides)

    expected_overrides = {"KEEP_ME": "1"}
    if expected is not None:
        expected_overrides[_ROLE_ENV] = expected
    assert configure.call_args.kwargs["env_overrides"] == expected_overrides
    assert overrides == snapshot


@pytest.mark.parametrize(
    "ambient,expected",
    [
        ("context", {_ROLE_ENV: "context"}),
        ("gen0", {_ROLE_ENV: "gen0"}),
        ("coordinator", None),
        (None, None),
    ],
)
def test_llm_forwards_known_worker_role_with_default_env_overrides(monkeypatch, ambient, expected):
    monkeypatch.setenv(_ROLE_ENV, "")
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)
    if ambient is not None:
        monkeypatch.setenv(_ROLE_ENV, ambient)

    configure = Mock(side_effect=RuntimeError("configured"))
    monkeypatch.setattr(TorchLlmArgs, "__init__", configure)
    with pytest.raises(RuntimeError, match="configured"):
        BaseLLM("dummy", backend="pytorch")

    assert configure.call_args.kwargs.get("env_overrides") == expected


def _load_perf_sanity_server_config_cls():
    perf_sanity = (
        Path(__file__).resolve().parents[2]
        / "integration"
        / "defs"
        / "perf"
        / "test_perf_sanity.py"
    )
    tree = ast.parse(perf_sanity.read_text(), filename=str(perf_sanity))
    cls_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "ServerConfig"
        ),
        None,
    )
    assert cls_node is not None, "test_perf_sanity.py no longer defines ServerConfig"
    namespace = {
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "os": os,
        "CheckpointIoExperimentAssignment": object,
        "_unassigned_checkpoint_io_experiment": lambda reason: reason,
        "force_num_accepted_tokens_from_env_str": lambda env_vars: 0,
        "get_model_dir": lambda model_name: f"/nonexistent/{model_name}",
    }
    exec(compile(ast.Module(body=[cls_node], type_ignores=[]), str(perf_sanity), "exec"), namespace)
    return namespace["ServerConfig"]


@pytest.mark.parametrize(
    "run_type,expected_role",
    [
        ("ctx", "context"),
        ("gen", "generation"),
        ("aggr", None),
        (None, None),
    ],
)
def test_perf_sanity_server_config_to_cmd_server_role(tmp_path, run_type, expected_role):
    server_config_cls = _load_perf_sanity_server_config_cls()
    data = {"model_name": "dummy-model"}
    if run_type is not None:
        data["disagg_run_type"] = run_type
    cmd = server_config_cls(data).to_cmd(str(tmp_path))
    if expected_role is None:
        assert "--server_role" not in cmd
    else:
        idx = cmd.index("--server_role")
        assert cmd[idx + 1] == expected_role


@pytest.mark.parametrize(
    "raw_role,is_context",
    [
        ("context", True),
        ("CONTEXT", True),
        ("ctx0", True),
        ("generation", False),
        ("GENERATION", False),
        ("gen0", False),
        ("coordinator", False),
        (None, False),
    ],
)
def test_downstream_context_readers_normalize_disagg_role(monkeypatch, raw_role, is_context):
    monkeypatch.setenv(_ROLE_ENV, "")
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    if raw_role is not None:
        monkeypatch.setenv(_ROLE_ENV, raw_role)
    monkeypatch.setenv("TRTLLM_V41_DECODER_BOUNDED_REPLAY", "1")

    spec_cfg = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(is_dspark=lambda: True),
        draft_is_embedded_in_target=True,
    )
    assert is_fp4_mla_context_only_cache(True) is is_context
    assert is_fp4_mla_context_only_cache(False) is False
    assert _is_disagg_context_server(True) is is_context
    assert _is_disagg_context_server(False) is False
    assert disagg_context_decoder_skipping_enabled(True) is is_context
    assert disagg_context_draft_kv_only_enabled(spec_cfg) is is_context

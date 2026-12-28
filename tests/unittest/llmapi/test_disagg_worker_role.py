# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""trtllm-serve forwards an explicit disaggregated server role to MPI workers."""

import ast
import copy
import importlib
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest.mock import Mock

import pytest

from tensorrt_llm._errors import ConfigInputError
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
from tensorrt_llm.executor import rpc_worker as rpc_worker_mod
from tensorrt_llm.executor import worker as worker_mod
from tensorrt_llm.llmapi import llm as llm_mod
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


class _FakeQueue:
    def __init__(self, *args, **kwargs):
        pass

    def get(self):
        return None

    def put(self, _item):
        pass

    def close(self):
        pass

    def notify_with_retry(self, _item):
        return True


class _FakeComm:
    def __init__(self, *, rank: int = 0, barrier_error: Optional[Exception] = None):
        self._rank = rank
        self._barrier_error = barrier_error

    def Get_rank(self):
        return self._rank

    def barrier(self):
        if self._barrier_error is not None:
            raise self._barrier_error

    def allgather(self, value):
        return [value]

    def bcast(self, value, root=0):
        return value


def _patch_worker_harness(monkeypatch, *, rank: int = 0, barrier_error: Optional[Exception] = None):
    comm = _FakeComm(rank=rank, barrier_error=barrier_error)
    monkeypatch.delenv("TRTLLM_WORKER_PRINT_STACKS_PERIOD", raising=False)
    monkeypatch.delenv("TLLM_ENGINE_PROTO_MODE", raising=False)
    monkeypatch.setattr(worker_mod, "mpi_comm", lambda: comm)
    monkeypatch.setattr(worker_mod, "mpi_rank", lambda: rank)
    monkeypatch.setattr(worker_mod, "set_mpi_session_cpp", lambda _c: None)
    monkeypatch.setattr(worker_mod, "get_zmq_wire_mode", lambda: "off")
    monkeypatch.setattr(worker_mod, "IpcQueue", _FakeQueue)
    monkeypatch.setattr(worker_mod, "FusedIpcQueue", _FakeQueue)
    monkeypatch.setattr(worker_mod, "_run_worker_post_barrier_prelude", lambda **_kw: rank == 0)
    monkeypatch.setattr(
        worker_mod, "configure_moe_launch_queues", lambda _m, overrides, **_kw: overrides
    )


def _run_worker_launch(
    entrypoint: str,
    *,
    env_overrides: Optional[dict],
    observed: list[tuple[Optional[str], bool, bool]],
    fail_on_init: bool = False,
):
    llm_args = SimpleNamespace(backend="pytorch", env_overrides=env_overrides, moe_config=None)

    class _RecordingWorker:
        def __init__(self, *_args, **_kwargs):
            observed.append(
                (
                    os.environ.get(_ROLE_ENV),
                    _ROLE_ENV in os.environ,
                    is_fp4_mla_context_only_cache(True),
                )
            )
            if fail_on_init:
                raise RuntimeError("startup failure")
            self.engine = SimpleNamespace()
            self.rank = 0
            self.await_response_thread = None
            self._await_response_helper = SimpleNamespace()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def set_result_queue(self, _queue):
            pass

        def set_postproc_queues(self, _queues):
            pass

        def set_stats_queues(self, *_args):
            pass

        def set_kv_events_queues(self, *_args):
            pass

        def block_subordinates(self):
            pass

        def start_thread(self, *_args, **_kwargs):
            pass

        def shutdown(self):
            pass

    if entrypoint == "worker_main":
        queues = SimpleNamespace(
            request_queue_addr=("inproc://req", None),
            result_queue_addr=("inproc://res", None),
            worker_init_status_queue_addr=("inproc://init", None),
            resource_governor_queue_addr=None,
            frontend_result_queue_addrs=None,
            worker_stats_queue_addr=("inproc://stats", None),
            kv_cache_events_queue_addr=("inproc://kv", None),
            request_error_queue_addr=("inproc://err", None),
            supervised_config=None,
        )
        worker_mod.worker_main(
            worker_queues=queues,
            log_level="info",
            worker_cls=_RecordingWorker,
            llm_args=llm_args,
        )
    else:
        worker_mod.direct_worker_main(
            log_level="info",
            leader_runner=lambda _w: None,
            worker_cls=_RecordingWorker,
            llm_args=llm_args,
        )


def _capture_forwarded_overrides(monkeypatch, **llm_kwargs) -> Optional[dict]:
    configure = Mock(side_effect=RuntimeError("configured"))
    monkeypatch.setattr(TorchLlmArgs, "__init__", configure)
    with pytest.raises(RuntimeError, match="configured"):
        BaseLLM("dummy", backend="pytorch", **llm_kwargs)
    return configure.call_args.kwargs.get("env_overrides")


@pytest.mark.parametrize(
    "entrypoint,initial_role,first_launch_fails",
    [
        ("worker_main", None, False),
        ("worker_main", "generation", False),
        ("direct_worker_main", None, False),
        ("direct_worker_main", "generation", False),
        ("worker_main", None, True),
        ("direct_worker_main", "generation", True),
    ],
)
def test_worker_reused_pool_restores_disagg_role_across_launches(
    monkeypatch, entrypoint, initial_role, first_launch_fails
):
    assert pickle.loads(pickle.dumps(getattr(worker_mod, entrypoint))) is getattr(
        worker_mod, entrypoint
    )
    monkeypatch.setenv(_ROLE_ENV, "")
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)

    monkeypatch.setenv(_ROLE_ENV, "ctx0")
    first_overrides = _capture_forwarded_overrides(monkeypatch)
    assert first_overrides == {_ROLE_ENV: "ctx0"}

    monkeypatch.delenv(_ROLE_ENV, raising=False)
    second_overrides = _capture_forwarded_overrides(monkeypatch)
    assert second_overrides is None

    for rank in (0, 1):
        _patch_worker_harness(monkeypatch, rank=rank)
        monkeypatch.delenv(_ROLE_ENV, raising=False)
        if initial_role is not None:
            monkeypatch.setenv(_ROLE_ENV, initial_role)

        observed: list[tuple[Optional[str], bool, bool]] = []
        if first_launch_fails:
            if entrypoint == "worker_main" and rank == 0:
                _run_worker_launch(
                    entrypoint,
                    env_overrides=copy.deepcopy(first_overrides),
                    observed=observed,
                    fail_on_init=True,
                )
            else:
                with pytest.raises(RuntimeError, match="startup failure"):
                    _run_worker_launch(
                        entrypoint,
                        env_overrides=copy.deepcopy(first_overrides),
                        observed=observed,
                        fail_on_init=True,
                    )
        else:
            _run_worker_launch(
                entrypoint,
                env_overrides=copy.deepcopy(first_overrides),
                observed=observed,
            )

        assert os.environ.get(_ROLE_ENV) == initial_role
        assert (_ROLE_ENV in os.environ) is (initial_role is not None)

        _run_worker_launch(
            entrypoint,
            env_overrides=copy.deepcopy(second_overrides),
            observed=observed,
        )

        assert observed == [
            ("ctx0", True, True),
            (initial_role, initial_role is not None, False),
        ]
        assert os.environ.get(_ROLE_ENV) == initial_role
        assert (_ROLE_ENV in os.environ) is (initial_role is not None)


def test_direct_worker_pre_barrier_failure_restores_disagg_role(monkeypatch):
    monkeypatch.setenv(_ROLE_ENV, "")
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    _patch_worker_harness(monkeypatch, rank=0, barrier_error=RuntimeError("barrier failed"))

    observed: list[tuple[Optional[str], bool, bool]] = []
    with pytest.raises(RuntimeError, match="barrier failed"):
        _run_worker_launch(
            "direct_worker_main",
            env_overrides={_ROLE_ENV: "ctx0"},
            observed=observed,
        )

    assert observed == []
    assert _ROLE_ENV not in os.environ


@pytest.mark.parametrize("initial_role", ["generation", None])
def test_llm_failed_init_restores_parent_disagg_role(monkeypatch, initial_role):
    monkeypatch.setenv(_ROLE_ENV, "")
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)
    if initial_role is not None:
        monkeypatch.setenv(_ROLE_ENV, initial_role)

    with pytest.raises(ConfigInputError):
        BaseLLM("dummy", backend="invalid", env_overrides={_ROLE_ENV: "context"})

    assert os.environ.get(_ROLE_ENV) == initial_role
    assert (_ROLE_ENV in os.environ) is (initial_role is not None)

    second_overrides = _capture_forwarded_overrides(monkeypatch)
    expected_overrides = {_ROLE_ENV: initial_role} if initial_role is not None else None
    assert second_overrides == expected_overrides

    _patch_worker_harness(monkeypatch, rank=0)
    observed: list[tuple[Optional[str], bool, bool]] = []
    _run_worker_launch(
        "worker_main",
        env_overrides=copy.deepcopy(second_overrides),
        observed=observed,
    )
    assert observed == [(initial_role, initial_role is not None, False)]


def test_rpc_worker_main_task_restores_disagg_role(monkeypatch):
    main_task = rpc_worker_mod.RpcWorker.main_task
    assert pickle.loads(pickle.dumps(main_task)) is main_task
    monkeypatch.setenv(_ROLE_ENV, "")
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    monkeypatch.setattr(rpc_worker_mod, "mpi_rank", lambda: 1)
    monkeypatch.setattr(rpc_worker_mod, "enable_llm_debug", lambda: False)
    monkeypatch.setattr(rpc_worker_mod, "uses_collective_shutdown", lambda _a: False)

    observed: list[tuple[Optional[str], bool, bool]] = []
    fail_flag = [True]

    class _FakeRpcWorker:
        def __init__(self, *, llm_args=None, **_kw):
            if llm_args is not None and llm_args.env_overrides:
                os.environ.update(llm_args.env_overrides)
            observed.append(
                (
                    os.environ.get(_ROLE_ENV),
                    _ROLE_ENV in os.environ,
                    is_fp4_mla_context_only_cache(True),
                )
            )
            self._rpc_collective_shutdown = False

        def setup_engine(self):
            if fail_flag[0]:
                raise RuntimeError("rpc setup failure")

    monkeypatch.setattr(rpc_worker_mod, "RpcWorker", _FakeRpcWorker)

    # First launch fails after overriding a pre-existing generation role.
    monkeypatch.setenv(_ROLE_ENV, "generation")
    with pytest.raises(RuntimeError, match="rpc setup failure"):
        main_task(
            "tcp://127.0.0.1:0",
            llm_args=SimpleNamespace(env_overrides={_ROLE_ENV: "ctx0"}),
        )
    assert os.environ.get(_ROLE_ENV) == "generation"

    # Second launch omits the role and observes the restored generation role.
    fail_flag[0] = False
    main_task(
        "tcp://127.0.0.1:0",
        llm_args=SimpleNamespace(env_overrides=None),
    )
    assert observed == [("ctx0", True, True), ("generation", True, False)]
    assert os.environ.get(_ROLE_ENV) == "generation"


def test_llm_build_failure_and_shutdown_restore_parent_disagg_role(monkeypatch):
    monkeypatch.setenv(_ROLE_ENV, "")
    monkeypatch.delenv(_ROLE_ENV, raising=False)
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)

    fake_args = SimpleNamespace(
        model="dummy",
        kv_connector_config=None,
        mpi_session=None,
        post_processor_hook=None,
        parallel_config=SimpleNamespace(is_multi_gpu=False, world_size=1),
        otlp_traces_endpoint=None,
        env_overrides=None,
    )

    class _FakeTorchLlmArgs(TorchLlmArgs):
        def __new__(cls, **_kw):
            return fake_args

    monkeypatch.setattr(BaseLLM, "_capture_usage_startup", lambda self, **_kw: None)
    monkeypatch.setattr(BaseLLM, "_record_usage_shutdown", lambda self: None)
    monkeypatch.setattr(llm_mod.exception_handler, "register", lambda *_a, **_kw: None)
    monkeypatch.setattr(llm_mod.atexit, "register", lambda *_a, **_kw: None)

    with monkeypatch.context() as ctx:
        ctx.setattr(llm_mod, "TorchLlmArgs", _FakeTorchLlmArgs)

        # 1. Post-args _build_model failure restores a pre-existing parent role.
        monkeypatch.setenv(_ROLE_ENV, "generation")
        ctx.setattr(
            BaseLLM,
            "_build_model",
            lambda self: (_ for _ in ()).throw(RuntimeError("build failed")),
        )
        with pytest.raises(RuntimeError, match="build failed"):
            BaseLLM("dummy", backend="pytorch", env_overrides={_ROLE_ENV: "context"})
        assert os.environ.get(_ROLE_ENV) == "generation"

        # 2. Successful init keeps the override until shutdown(), then removes an absent key.
        monkeypatch.delenv(_ROLE_ENV, raising=False)
        ctx.setattr(BaseLLM, "_build_model", lambda self: None)
        llm = BaseLLM("dummy", backend="pytorch", env_overrides={_ROLE_ENV: "context"})
        assert os.environ.get(_ROLE_ENV) == "context"

        llm.shutdown()
        assert _ROLE_ENV not in os.environ

    assert _capture_forwarded_overrides(monkeypatch) is None

# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Regression tests for the chunked prefill fallback sync.

The MLA gate in ``create_py_executor`` disables chunked prefill on
unsupported SM versions. The gate must also clear the user-facing flag
on ``llm_args``. The worker reports the effective flag in
``get_engine_config``. ``BaseLLM`` copies the flag to the frontend
before prompt validation. Block reuse changes the validation rule
only for the gate transition. The scheduler subtracts the reusable
prefix from the prompt length.
"""

import ast
import sys
import threading
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, List, Optional

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor_creator
from tensorrt_llm._torch.pyexecutor.py_executor_creator import (
    _MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS,
    _MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS,
    _disable_mla_chunked_prefill_on_unsupported_sm,
)
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.rpc.rpc_common import RPCError
from tensorrt_llm.executor.utils import RequestRejectedError
from tensorrt_llm.llmapi.engine_client.executor import (
    ENGINE_CONFIG_RPC_TIMEOUT_S,
    GenerationExecutor,
)
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy
from tensorrt_llm.llmapi.llm import _SYNC_RETRY_BACKOFF_S, _SYNC_RETRY_MAX_BACKOFF_S, LLM
from tensorrt_llm.mapping import CpType
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def _make_model_engine(chunked_prefill: bool) -> SimpleNamespace:
    return SimpleNamespace(attn_runtime_features=SimpleNamespace(chunked_prefill=chunked_prefill))


@pytest.mark.parametrize("sm_version", [75, 89, 121])
def test_mla_gate_disables_chunked_prefill_on_unsupported_sm(sm_version: int) -> None:
    """An unsupported SM version clears the args flag and the runtime flag.

    SM75 is the Tesla T4 case. SM121 supports block reuse only.
    """
    llm_args = SimpleNamespace(enable_chunked_prefill=True)
    model_engine = _make_model_engine(chunked_prefill=True)

    effective = _disable_mla_chunked_prefill_on_unsupported_sm(
        llm_args, model_engine, True, sm_version
    )

    assert effective is False
    assert llm_args.enable_chunked_prefill is False
    assert model_engine.attn_runtime_features.chunked_prefill is False


@pytest.mark.parametrize("sm_version", list(_MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS))
def test_mla_gate_preserves_chunked_prefill_on_supported_sm(sm_version: int) -> None:
    """A supported SM version leaves chunked prefill enabled everywhere."""
    llm_args = SimpleNamespace(enable_chunked_prefill=True)
    model_engine = _make_model_engine(chunked_prefill=True)

    effective = _disable_mla_chunked_prefill_on_unsupported_sm(
        llm_args, model_engine, True, sm_version
    )

    assert effective is True
    assert llm_args.enable_chunked_prefill is True
    assert model_engine.attn_runtime_features.chunked_prefill is True


def test_sm107_supports_chunked_prefill_explicitly() -> None:
    """SM107 supports chunked prefill. The test pins SM107 by number."""
    assert 107 in _MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS
    llm_args = SimpleNamespace(enable_chunked_prefill=True)
    model_engine = _make_model_engine(chunked_prefill=True)

    effective = _disable_mla_chunked_prefill_on_unsupported_sm(llm_args, model_engine, True, 107)

    assert effective is True
    assert llm_args.enable_chunked_prefill is True
    assert model_engine.attn_runtime_features.chunked_prefill is True


def test_creator_calls_mla_helper_and_uses_its_return_value() -> None:
    """``_create_py_executor`` calls the helper and keeps its return value."""
    source = Path(py_executor_creator.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    create_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_create_py_executor"
    )
    helper_assignments = [
        node
        for node in ast.walk(create_fn)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "enable_chunked_context" for t in node.targets)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_disable_mla_chunked_prefill_on_unsupported_sm"
    ]

    assert len(helper_assignments) == 1


def test_sm121_supports_cache_reuse_but_not_chunked_prefill() -> None:
    """SM121 supports block reuse. SM121 does not support chunked prefill."""
    assert 121 in _MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS
    assert 121 not in _MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS


def test_mla_gate_is_noop_when_chunked_prefill_is_already_off() -> None:
    """The gate does nothing when chunked prefill is already off."""
    llm_args = SimpleNamespace(enable_chunked_prefill=False)
    model_engine = _make_model_engine(chunked_prefill=True)

    effective = _disable_mla_chunked_prefill_on_unsupported_sm(llm_args, model_engine, False, 89)

    assert effective is False
    assert llm_args.enable_chunked_prefill is False
    assert model_engine.attn_runtime_features.chunked_prefill is True


@pytest.mark.parametrize("sm_version", [None, 0])
def test_mla_gate_is_noop_without_sm_version(sm_version: Optional[int]) -> None:
    """The gate does nothing when the SM version is unknown."""
    llm_args = SimpleNamespace(enable_chunked_prefill=True)
    model_engine = _make_model_engine(chunked_prefill=True)

    effective = _disable_mla_chunked_prefill_on_unsupported_sm(
        llm_args, model_engine, True, sm_version
    )

    assert effective is True
    assert llm_args.enable_chunked_prefill is True
    assert model_engine.attn_runtime_features.chunked_prefill is True


def _make_worker(
    llm_args: Optional[SimpleNamespace], engine: Optional[SimpleNamespace] = None
) -> SimpleNamespace:
    """Create a minimal worker with the real ``get_engine_config`` method."""
    worker = SimpleNamespace(llm_args=llm_args, engine=engine)
    worker.get_engine_config = MethodType(BaseWorker.get_engine_config, worker)
    return worker


@pytest.mark.parametrize("enable_chunked_prefill", [True, False])
def test_worker_reports_effective_chunked_prefill_without_engine(
    enable_chunked_prefill: bool,
) -> None:
    """The worker reports the args flags before engine creation completes."""
    worker = _make_worker(
        SimpleNamespace(
            enable_chunked_prefill=enable_chunked_prefill,
            kv_cache_config=SimpleNamespace(enable_block_reuse=True),
        ),
        engine=SimpleNamespace(model_engine=None),
    )

    assert worker.get_engine_config() == {
        "enable_chunked_prefill": enable_chunked_prefill,
        "enable_block_reuse": True,
    }


def test_worker_reports_effective_chunked_prefill_with_engine() -> None:
    """The worker reports the args flag with the full engine config."""
    model_config = SimpleNamespace(
        torch_dtype=None,
        pretrained_config=SimpleNamespace(
            get_text_config=lambda: SimpleNamespace(torch_dtype=None)
        ),
        quant_config=SimpleNamespace(kv_cache_quant_algo=None, quant_algo=None),
    )
    engine = SimpleNamespace(
        model_engine=SimpleNamespace(model=SimpleNamespace(model_config=model_config))
    )
    worker = _make_worker(
        SimpleNamespace(
            enable_chunked_prefill=False,
            kv_cache_config=SimpleNamespace(enable_block_reuse=True),
        ),
        engine=engine,
    )

    config = worker.get_engine_config()

    assert config["enable_chunked_prefill"] is False
    assert config["enable_block_reuse"] is True
    assert config["dtype"] is None
    assert config["kv_cache_dtype"] is None
    assert config["quantization"] is None


def test_worker_reports_none_chunked_prefill_without_llm_args() -> None:
    """The worker reports ``None`` when no ``llm_args`` object exists."""
    worker = _make_worker(None, engine=SimpleNamespace(model_engine=None))

    assert worker.get_engine_config() == {
        "enable_chunked_prefill": None,
        "enable_block_reuse": None,
    }


def _make_rpc_client(config: Any, recorded: Optional[dict] = None) -> SimpleNamespace:
    def _remote(**kwargs: Any) -> Any:
        if recorded is not None:
            recorded.update(kwargs)
        return config

    return SimpleNamespace(get_engine_config=lambda: SimpleNamespace(remote=_remote))


def _make_failing_rpc_client() -> SimpleNamespace:
    """Create an RPC client that raises ``RPCError`` on every call."""

    def _raise(**kwargs: Any) -> None:
        raise RPCError("worker unavailable")

    return SimpleNamespace(get_engine_config=lambda: SimpleNamespace(remote=_raise))


def _make_proxy(cls: type, rpc_client: Optional[SimpleNamespace]) -> Any:
    proxy = object.__new__(cls)
    proxy.rpc_client = rpc_client
    return proxy


def test_rpc_proxy_propagates_engine_config() -> None:
    """The RPC proxy returns the rank-0 engine config through RPC."""
    config = {"enable_chunked_prefill": False, "dtype": None}
    proxy = _make_proxy(GenerationExecutorRpcProxy, _make_rpc_client(config))

    assert proxy.get_engine_config() == config


def test_rpc_proxy_engine_config_lookup_is_bounded() -> None:
    """The RPC proxy bounds the metadata RPC with an explicit timeout."""
    recorded: dict = {}
    proxy = _make_proxy(GenerationExecutorRpcProxy, _make_rpc_client({"dtype": None}, recorded))

    assert proxy.get_engine_config() == {"dtype": None}
    assert recorded.get("timeout") == ENGINE_CONFIG_RPC_TIMEOUT_S


def test_rpc_proxy_returns_empty_config_on_rpc_failure() -> None:
    """The RPC proxy returns an empty dict when the RPC call fails."""
    proxy = _make_proxy(GenerationExecutorRpcProxy, _make_failing_rpc_client())

    assert proxy.get_engine_config() == {}


def test_rpc_proxy_returns_empty_config_on_non_dict_response() -> None:
    """The RPC proxy returns an empty dict for a non-dict RPC response."""
    proxy = _make_proxy(GenerationExecutorRpcProxy, _make_rpc_client("not-a-dict"))

    assert proxy.get_engine_config() == {}


_CONTROL_PB2_STUB = SimpleNamespace(RUNTIME_METADATA_KIND_ENGINE_CONFIG=5)


def _make_ipc_proxy(
    monkeypatch: pytest.MonkeyPatch, metadata_result: Any, recorded: Optional[dict] = None
) -> GenerationExecutorProxy:
    """Create an IPC proxy whose runtime metadata lookup is stubbed.

    The generated contract protobufs may be absent from a source checkout,
    so a stub module supplies ``control_pb2``.
    """
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm.contracts.engine.v1.bindings",
        SimpleNamespace(control_pb2=_CONTROL_PB2_STUB),
    )
    proxy = object.__new__(GenerationExecutorProxy)

    def _get_runtime_metadata(
        kind: int, legacy_method: str, *, timeout: Optional[float] = None
    ) -> Any:
        if recorded is not None:
            recorded.update(kind=kind, legacy_method=legacy_method, timeout=timeout)
        return metadata_result

    proxy._get_runtime_metadata = _get_runtime_metadata
    return proxy


def test_ipc_proxy_propagates_engine_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """The IPC proxy returns the rank-0 engine config from runtime metadata."""
    config = {"enable_chunked_prefill": False, "dtype": None}
    proxy = _make_ipc_proxy(monkeypatch, config)

    assert proxy.get_engine_config() == config


def test_ipc_proxy_engine_config_lookup_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The IPC proxy bounds the metadata lookup with an explicit timeout."""
    recorded: dict = {}
    proxy = _make_ipc_proxy(monkeypatch, {"dtype": None}, recorded)

    assert proxy.get_engine_config() == {"dtype": None}
    assert recorded.get("timeout") == ENGINE_CONFIG_RPC_TIMEOUT_S
    assert recorded.get("kind") == _CONTROL_PB2_STUB.RUNTIME_METADATA_KIND_ENGINE_CONFIG


def test_ipc_proxy_returns_empty_config_when_metadata_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The IPC proxy returns an empty dict when metadata is unavailable."""
    proxy = _make_ipc_proxy(monkeypatch, None)

    assert proxy.get_engine_config() == {}


def test_runtime_metadata_shares_deadline_across_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The legacy fallback gets only the time the control attempt left.

    Auto mode can try the control client and then the legacy RPC. Both
    attempts share one 30-second deadline.
    """
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy

    clock = [1000.0]
    monkeypatch.setattr(
        "tensorrt_llm.llmapi.engine_client.proxy.time.monotonic",
        lambda: clock[0],
    )

    control_pb2 = SimpleNamespace(
        GetRuntimeMetadataRequest=lambda kind: SimpleNamespace(kind=kind),
        GetRuntimeMetadataResponse=type("_Response", (), {}),
        RUNTIME_METADATA_KIND_ENGINE_CONFIG=5,
    )
    common_pb2 = SimpleNamespace(ERROR_CODE_UNSUPPORTED=1)

    def _control_call(method: Any, request: Any, timeout: Any = None) -> Any:
        assert timeout == ENGINE_CONFIG_RPC_TIMEOUT_S
        clock[0] += 20.0
        raise TimeoutError("control lookup timed out")

    recorded: dict = {}

    def _remote(timeout: Any = None) -> dict:
        recorded["timeout"] = timeout
        return {"enable_chunked_prefill": False}

    proxy = object.__new__(GenerationExecutorProxy)
    proxy._proto_control_client = SimpleNamespace(call=_control_call)
    proxy._serve_engine_wire_mode = "auto"
    proxy.rpc_client = SimpleNamespace(get_engine_config=lambda: SimpleNamespace(remote=_remote))

    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm.contracts.engine.v1.bindings",
        SimpleNamespace(common_pb2=common_pb2, control_pb2=control_pb2),
    )
    zmq_control = SimpleNamespace(
        ControlMethod=SimpleNamespace(GET_RUNTIME_METADATA=1),
        ZmqControlError=type("_ZmqControlError", (Exception,), {}),
        decode_runtime_metadata=lambda data: {},
    )
    zmq_transport = SimpleNamespace(FrameFormatError=type("_FrameFormatError", (Exception,), {}))
    monkeypatch.setitem(sys.modules, "tensorrt_llm.executor.zmq_wire.control", zmq_control)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.executor.zmq_wire.transport", zmq_transport)

    result = proxy._get_runtime_metadata(
        5, "get_engine_config", timeout=ENGINE_CONFIG_RPC_TIMEOUT_S
    )

    assert result == {"enable_chunked_prefill": False}
    assert recorded["timeout"] == ENGINE_CONFIG_RPC_TIMEOUT_S - 20.0


def _make_ray_executor(
    monkeypatch: pytest.MonkeyPatch,
    get_result: Any,
    refs: Optional[list] = None,
    recorded: Optional[dict] = None,
):
    """Create a RayExecutor shell with bounded metadata lookup stubs."""
    recorded = {} if recorded is None else recorded
    pytest.importorskip("ray")
    import ray as ray_module

    from tensorrt_llm.llmapi.engine_client.ray_executor import RayExecutor

    executor = object.__new__(RayExecutor)
    executor._memory_control_lock = threading.Lock()
    executor._memory_operation_active = None
    executor._memory_control_failed = False
    executor._memory_parked_tags = set()
    monkeypatch.setattr(
        executor,
        "_collective_rpc_refs",
        lambda method, *args, **kwargs: (refs if refs is not None else ["ref"]),
        raising=False,
    )

    def _get(object_refs, timeout=None):
        recorded["timeout"] = timeout
        if isinstance(get_result, BaseException):
            raise get_result
        return get_result

    monkeypatch.setattr(ray_module, "get", _get)
    return executor, ray_module


def test_ray_executor_propagates_engine_config_from_rank_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Ray executor returns the rank-0 engine config."""
    executor, _ = _make_ray_executor(monkeypatch, get_result=[{"enable_chunked_prefill": False}])

    assert executor.get_engine_config() == {"enable_chunked_prefill": False}


def test_ray_executor_returns_empty_config_on_bad_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Ray executor returns an empty dict for a bad collective response."""
    executor, _ = _make_ray_executor(monkeypatch, get_result=[])

    assert executor.get_engine_config() == {}


def test_ray_executor_returns_empty_config_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Ray executor returns an empty dict when the lookup times out."""
    pytest.importorskip("ray")
    import ray as ray_module

    class _FakeGetTimeoutError(Exception):
        pass

    monkeypatch.setattr(
        ray_module.exceptions, "GetTimeoutError", _FakeGetTimeoutError, raising=False
    )
    recorded: dict = {}
    executor, _ = _make_ray_executor(
        monkeypatch, get_result=_FakeGetTimeoutError("timed out"), recorded=recorded
    )

    assert executor.get_engine_config() == {}
    assert recorded.get("timeout") == ENGINE_CONFIG_RPC_TIMEOUT_S


def test_generation_executor_default_engine_config_is_empty() -> None:
    """The base executor returns an empty engine config by default."""
    assert GenerationExecutor.get_engine_config(SimpleNamespace()) == {}


class _FrontendLLM:
    """Drive real ``BaseLLM`` checks without a checkpoint or a GPU."""

    _check_arguments = LLM._check_arguments
    _sync_effective_llm_args = LLM._sync_effective_llm_args
    _check_one_model_speculative_sampling = LLM._check_one_model_speculative_sampling
    _is_remote_engine_frontend = False

    def __init__(
        self,
        *,
        enable_chunked_prefill: bool,
        enable_block_reuse: bool = False,
        max_num_tokens: Optional[int] = 128,
        cp_size: int = 1,
        cp_type: Optional[CpType] = None,
        executor: Any = None,
    ) -> None:
        cp_config = None
        if cp_type is not None:
            cp_config = SimpleNamespace(cp_type=cp_type)
        self.args = SimpleNamespace(
            backend="pytorch",
            enable_chunked_prefill=enable_chunked_prefill,
            max_num_tokens=max_num_tokens,
            kv_cache_config=SimpleNamespace(enable_block_reuse=enable_block_reuse),
            parallel_config=SimpleNamespace(cp_size=cp_size, cp_config=cp_config),
            speculative_config=None,
        )
        self._executor = executor
        self._effective_llm_args_synced = False
        self._effective_llm_args_retry_delay = 0.0
        self._effective_llm_args_next_sync_at = 0.0
        self._requested_enable_chunked_prefill = enable_chunked_prefill
        self._chunked_prefill_disabled_by_gate = False
        self._effective_enable_block_reuse = None


def _check(frontend: _FrontendLLM, prompt_len: int, *, is_gen_only: bool = False) -> None:
    frontend._check_arguments(prompt_len, SamplingParams(max_tokens=4), is_gen_only=is_gen_only)


def test_check_arguments_rejects_oversize_prompt() -> None:
    """Chunked prefill off and reuse off rejects an oversize prompt."""
    frontend = _FrontendLLM(enable_chunked_prefill=False, enable_block_reuse=False)

    with pytest.raises(RequestRejectedError, match="should not exceed"):
        _check(frontend, 200)


def test_check_arguments_rejects_oversize_when_chunked_requested_off() -> None:
    """Requested chunked off keeps validation active despite block reuse.

    Block reuse defaults to on. Chunked prefill defaults to off. The
    default configuration must keep the clean frontend rejection. An
    oversize cache-miss prompt cannot run without chunking.
    """
    frontend = _FrontendLLM(enable_chunked_prefill=False, enable_block_reuse=True)

    with pytest.raises(RequestRejectedError, match="should not exceed"):
        _check(frontend, 200)


def test_gate_transition_allows_oversize_prompt_with_effective_reuse() -> None:
    """The gate transition allows an oversize cache-hit prompt.

    SM121 with MLA is the motivating case. The user requested chunked
    prefill. The MLA gate disabled it. Effective block reuse stays on.
    The scheduler subtracts the reusable prefix from the prompt length.
    """
    frontend = _FrontendLLM(
        enable_chunked_prefill=True,
        enable_block_reuse=True,
        executor=SimpleNamespace(
            get_engine_config=lambda: {
                "enable_chunked_prefill": False,
                "enable_block_reuse": True,
            }
        ),
    )

    _check(frontend, 200)

    assert frontend.args.enable_chunked_prefill is False
    assert frontend._chunked_prefill_disabled_by_gate is True


def test_gate_transition_rejects_oversize_when_effective_reuse_off() -> None:
    """The gate transition does not bypass validation without effective reuse.

    The args request block reuse. The effective config reports reuse off.
    A runtime reuse gate can cause this state. Validation stays active.
    """
    frontend = _FrontendLLM(
        enable_chunked_prefill=True,
        enable_block_reuse=True,
        executor=SimpleNamespace(
            get_engine_config=lambda: {
                "enable_chunked_prefill": False,
                "enable_block_reuse": False,
            }
        ),
    )

    with pytest.raises(RequestRejectedError, match="should not exceed"):
        _check(frontend, 200)
    assert frontend._chunked_prefill_disabled_by_gate is True


def test_check_arguments_allows_oversize_prompt_with_chunked_prefill() -> None:
    """Chunked prefill on allows an oversize prompt."""
    frontend = _FrontendLLM(enable_chunked_prefill=True, enable_block_reuse=False)

    _check(frontend, 200)


def test_check_arguments_allows_gen_only_oversize_prompt() -> None:
    """A generation-only request skips the prompt length check."""
    frontend = _FrontendLLM(enable_chunked_prefill=False, enable_block_reuse=False)

    _check(frontend, 200, is_gen_only=True)


def test_check_arguments_scales_limit_with_context_parallel_size() -> None:
    """Context parallelism scales the prompt limit by the CP size."""
    frontend = _FrontendLLM(enable_chunked_prefill=False, cp_size=2)

    _check(frontend, 200)
    with pytest.raises(RequestRejectedError):
        _check(frontend, 300)


def test_check_arguments_ulysses_cp_does_not_scale_limit() -> None:
    """Ulysses CP does not scale the prompt limit."""
    frontend = _FrontendLLM(enable_chunked_prefill=False, cp_size=4, cp_type=CpType.ULYSSES)

    with pytest.raises(RequestRejectedError):
        _check(frontend, 200)


def test_sync_applies_effective_chunked_prefill_once() -> None:
    """The sync runs once and then validation uses the effective flag."""
    calls: List[int] = []

    def _get_engine_config() -> dict:
        calls.append(1)
        return {"enable_chunked_prefill": False, "enable_block_reuse": False}

    frontend = _FrontendLLM(
        enable_chunked_prefill=True,
        enable_block_reuse=False,
        executor=SimpleNamespace(get_engine_config=_get_engine_config),
    )

    with pytest.raises(RequestRejectedError):
        _check(frontend, 200)
    assert frontend.args.enable_chunked_prefill is False

    with pytest.raises(RequestRejectedError):
        _check(frontend, 200)
    assert len(calls) == 1


def test_sync_failure_keeps_args_and_validation_behavior() -> None:
    """An RPC failure in the sync leaves the frontend args unchanged."""
    calls: List[int] = []

    def _get_engine_config() -> dict:
        calls.append(1)
        raise RPCError("worker unavailable")

    frontend = _FrontendLLM(
        enable_chunked_prefill=True, executor=SimpleNamespace(get_engine_config=_get_engine_config)
    )

    assert frontend._sync_effective_llm_args() is False
    assert frontend.args.enable_chunked_prefill is True

    # Validation retries the sync. The stale flag still skips the limit.
    _check(frontend, 200)
    assert len(calls) == 2
    assert frontend._effective_llm_args_synced is False


def test_sync_retries_after_transient_failure_and_then_applies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient first failure does not block a later successful sync."""
    now = [500.0]
    monkeypatch.setattr("tensorrt_llm.llmapi.llm.time.monotonic", lambda: now[0])
    calls: List[int] = []

    def _get_engine_config() -> dict:
        calls.append(1)
        if len(calls) == 1:
            raise RPCError("worker unavailable")
        return {"enable_chunked_prefill": False, "enable_block_reuse": False}

    frontend = _FrontendLLM(
        enable_chunked_prefill=True,
        enable_block_reuse=False,
        executor=SimpleNamespace(get_engine_config=_get_engine_config),
    )

    # First attempt fails. The stale requested flag skips the limit.
    _check(frontend, 200)
    assert frontend._effective_llm_args_synced is False

    # The retry after the backoff succeeds. Validation uses the effective flag.
    now[0] += _SYNC_RETRY_BACKOFF_S
    with pytest.raises(RequestRejectedError):
        _check(frontend, 200)
    assert frontend.args.enable_chunked_prefill is False
    assert len(calls) == 2

    # A third check does not consult the executor again.
    with pytest.raises(RequestRejectedError):
        _check(frontend, 200)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "config",
    [
        {},
        None,
        "not-a-dict",
        {"dtype": None},
        {"enable_chunked_prefill": None},
    ],
)
def test_sync_rejects_unusable_configs(config: Any) -> None:
    """Empty, missing, and malformed configs never count as a sync."""
    frontend = _FrontendLLM(
        enable_chunked_prefill=True,
        executor=SimpleNamespace(get_engine_config=lambda: config),
    )

    assert frontend._sync_effective_llm_args() is False
    assert frontend.args.enable_chunked_prefill is True
    assert frontend._chunked_prefill_disabled_by_gate is False
    assert frontend._effective_llm_args_synced is False


def test_sync_swallows_unexpected_executor_exception() -> None:
    """An unexpected executor exception never breaks sync or validation."""

    def _get_engine_config() -> dict:
        raise RuntimeError("transport exploded")

    frontend = _FrontendLLM(
        enable_chunked_prefill=True, executor=SimpleNamespace(get_engine_config=_get_engine_config)
    )

    assert frontend._sync_effective_llm_args() is False
    assert frontend.args.enable_chunked_prefill is True
    _check(frontend, 200)


def test_sync_returns_true_on_successful_sync() -> None:
    """A valid effective config counts as a successful sync."""
    frontend = _FrontendLLM(
        enable_chunked_prefill=True,
        executor=SimpleNamespace(
            get_engine_config=lambda: {
                "enable_chunked_prefill": True,
                "enable_block_reuse": True,
            }
        ),
    )

    assert frontend._sync_effective_llm_args() is True
    assert frontend.args.enable_chunked_prefill is True
    assert frontend._chunked_prefill_disabled_by_gate is False
    assert frontend._effective_enable_block_reuse is True


def test_sync_is_noop_without_executor_config_method() -> None:
    """The sync does nothing when the executor has no config method."""
    frontend = _FrontendLLM(enable_chunked_prefill=True, executor=SimpleNamespace())

    assert frontend._sync_effective_llm_args() is False
    assert frontend.args.enable_chunked_prefill is True


def test_sync_is_noop_without_executor() -> None:
    """The sync does nothing when no executor exists."""
    frontend = _FrontendLLM(enable_chunked_prefill=True, executor=None)

    assert frontend._sync_effective_llm_args() is False
    assert frontend.args.enable_chunked_prefill is True


def test_lazy_sync_backoff_caps_without_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Many failed lookups keep the delay capped and later recover."""
    now = [0.0]
    monkeypatch.setattr("tensorrt_llm.llmapi.llm.time.monotonic", lambda: now[0])
    calls: List[int] = []
    recovered = [False]

    def _get_engine_config() -> dict:
        calls.append(1)
        if recovered[0]:
            return {"enable_chunked_prefill": False, "enable_block_reuse": False}
        raise RPCError("worker unavailable")

    frontend = _FrontendLLM(
        enable_chunked_prefill=True,
        enable_block_reuse=False,
        executor=SimpleNamespace(get_engine_config=_get_engine_config),
    )

    # Far more failures than an exponent of 1024 would need.
    for _ in range(1200):
        _check(frontend, 200)
        now[0] += _SYNC_RETRY_MAX_BACKOFF_S

    assert frontend._effective_llm_args_retry_delay == _SYNC_RETRY_MAX_BACKOFF_S
    assert len(calls) == 1200

    # The worker recovers. The next retry applies the effective flag.
    recovered[0] = True
    with pytest.raises(RequestRejectedError):
        _check(frontend, 200)
    assert frontend.args.enable_chunked_prefill is False
    assert frontend._effective_llm_args_synced is True


def test_sync_writes_derived_flags_before_chunked_flag() -> None:
    """A concurrent reader never sees chunked off with stale derived flags."""
    observed: List[Any] = []

    class _OrderCheckingArgs(SimpleNamespace):
        @property
        def enable_chunked_prefill(self) -> bool:
            return self._chunked

        @enable_chunked_prefill.setter
        def enable_chunked_prefill(self, value: bool) -> None:
            frontend = self._frontend
            observed.append(
                (frontend._chunked_prefill_disabled_by_gate, frontend._effective_enable_block_reuse)
            )
            self._chunked = value

    frontend = _FrontendLLM(
        enable_chunked_prefill=True,
        enable_block_reuse=True,
        executor=SimpleNamespace(
            get_engine_config=lambda: {
                "enable_chunked_prefill": False,
                "enable_block_reuse": True,
            }
        ),
    )
    args = _OrderCheckingArgs()
    args._frontend = frontend
    args._chunked = True
    frontend.args = args

    assert frontend._sync_effective_llm_args() is True

    # At the moment the chunked flag is written, the derived flags are final.
    assert observed == [(True, True)]


def test_lazy_sync_backs_off_and_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed lookup backs off, and a later retry after recovery applies."""
    now = [1000.0]
    monkeypatch.setattr("tensorrt_llm.llmapi.llm.time.monotonic", lambda: now[0])
    calls: List[int] = []
    responses: List[Any] = [
        RPCError("worker unavailable"),
        {
            "enable_chunked_prefill": False,
            "enable_block_reuse": False,
        },
    ]

    def _get_engine_config() -> dict:
        calls.append(1)
        response = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(response, Exception):
            raise response
        return response

    frontend = _FrontendLLM(
        enable_chunked_prefill=True,
        enable_block_reuse=False,
        executor=SimpleNamespace(get_engine_config=_get_engine_config),
    )

    # First request attempts the lookup and fails.
    _check(frontend, 200)
    assert len(calls) == 1

    # Requests during the backoff window make no lookup.
    for _ in range(3):
        _check(frontend, 200)
    assert len(calls) == 1

    # After the backoff, the retry succeeds and the guard is restored.
    now[0] += _SYNC_RETRY_BACKOFF_S
    with pytest.raises(RequestRejectedError):
        _check(frontend, 200)
    assert len(calls) == 2
    assert frontend.args.enable_chunked_prefill is False
    assert frontend._effective_llm_args_synced is True


class _FakeExecutor:
    """Executor stub for the constructor test."""

    def __init__(self, config: Optional[dict]) -> None:
        self._config = config
        self.calls = 0

    def get_engine_config(self) -> Optional[dict]:
        self.calls += 1
        return self._config

    def shutdown(self) -> None:
        return None


def test_constructor_syncs_effective_args_before_first_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real constructor applies the effective value before a request.

    Model loading and executor creation are stubbed. The requested value
    is True and the effective value is False.
    """
    executor = _FakeExecutor(
        {
            "enable_chunked_prefill": False,
            "enable_block_reuse": True,
        }
    )
    monkeypatch.setattr(LLM, "_build_model", lambda self: setattr(self, "_executor", executor))

    llm = LLM(
        model="dummy-model",
        backend="pytorch",
        gpus_per_node=1,
        enable_chunked_prefill=True,
        skip_tokenizer_init=True,
    )

    assert llm.args.enable_chunked_prefill is False
    assert llm._effective_llm_args_synced is True
    assert llm._chunked_prefill_disabled_by_gate is True
    assert executor.calls == 1

    llm._check_arguments(8, SamplingParams(max_tokens=4), is_gen_only=False)

    assert executor.calls == 1


def test_remote_frontend_skips_sync_and_prompt_limit() -> None:
    """A remote frontend does no sync and applies no local prompt limit."""
    calls: List[int] = []

    def _get_engine_config() -> dict:
        calls.append(1)
        return {"enable_chunked_prefill": False}

    frontend = _FrontendLLM(
        enable_chunked_prefill=True, executor=SimpleNamespace(get_engine_config=_get_engine_config)
    )
    frontend._is_remote_engine_frontend = True

    _check(frontend, 20000)

    assert calls == []
    assert frontend.args.enable_chunked_prefill is True

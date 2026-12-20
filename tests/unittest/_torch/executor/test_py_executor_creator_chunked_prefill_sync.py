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
before prompt validation. Block reuse changes the validation rule.
The scheduler subtracts the reusable prefix from the prompt length.
"""

from types import MethodType, SimpleNamespace
from typing import Any, List, Optional

import pytest

from tensorrt_llm._torch.pyexecutor.py_executor_creator import (
    _MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS,
    _MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS,
    _disable_mla_chunked_prefill_on_unsupported_sm,
)
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.rpc.rpc_common import RPCError
from tensorrt_llm.executor.utils import RequestRejectedError
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy
from tensorrt_llm.llmapi.llm import LLM
from tensorrt_llm.mapping import CpType
from tensorrt_llm.sampling_params import SamplingParams


def _make_model_engine(chunked_prefill: bool) -> SimpleNamespace:
    return SimpleNamespace(attn_runtime_features=SimpleNamespace(chunked_prefill=chunked_prefill))


@pytest.mark.parametrize("sm_version", [89, 121])
def test_mla_gate_disables_chunked_prefill_on_unsupported_sm(sm_version: int) -> None:
    """An unsupported SM version clears the args flag and the runtime flag."""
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
    """The worker reports the args flag before engine creation completes."""
    worker = _make_worker(
        SimpleNamespace(enable_chunked_prefill=enable_chunked_prefill),
        engine=SimpleNamespace(model_engine=None),
    )

    assert worker.get_engine_config() == {"enable_chunked_prefill": enable_chunked_prefill}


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
    worker = _make_worker(SimpleNamespace(enable_chunked_prefill=False), engine=engine)

    config = worker.get_engine_config()

    assert config["enable_chunked_prefill"] is False
    assert config["dtype"] is None
    assert config["kv_cache_dtype"] is None
    assert config["quantization"] is None


def test_worker_reports_none_chunked_prefill_without_llm_args() -> None:
    """The worker reports ``None`` when no ``llm_args`` object exists."""
    worker = _make_worker(None, engine=SimpleNamespace(model_engine=None))

    assert worker.get_engine_config() == {"enable_chunked_prefill": None}


def _make_rpc_client(config: Any) -> SimpleNamespace:
    return SimpleNamespace(get_engine_config=lambda: SimpleNamespace(remote=lambda: config))


def _make_failing_rpc_client() -> SimpleNamespace:
    """Create an RPC client that raises ``RPCError`` on every call."""

    def _raise() -> None:
        raise RPCError("worker unavailable")

    return SimpleNamespace(get_engine_config=lambda: SimpleNamespace(remote=_raise))


def _make_proxy(cls: type, rpc_client: Optional[SimpleNamespace]) -> Any:
    proxy = object.__new__(cls)
    proxy.rpc_client = rpc_client
    return proxy


@pytest.mark.parametrize("proxy_cls", [GenerationExecutorProxy, GenerationExecutorRpcProxy])
def test_proxy_propagates_engine_config(proxy_cls: type) -> None:
    """Both proxies return the rank-0 engine config through RPC."""
    config = {"enable_chunked_prefill": False, "dtype": None}
    proxy = _make_proxy(proxy_cls, _make_rpc_client(config))

    assert proxy.get_engine_config() == config


@pytest.mark.parametrize("proxy_cls", [GenerationExecutorProxy, GenerationExecutorRpcProxy])
def test_proxy_returns_empty_config_on_rpc_failure(proxy_cls: type) -> None:
    """Both proxies return an empty dict when the RPC call fails."""
    proxy = _make_proxy(proxy_cls, _make_failing_rpc_client())

    assert proxy.get_engine_config() == {}


@pytest.mark.parametrize("proxy_cls", [GenerationExecutorProxy, GenerationExecutorRpcProxy])
def test_proxy_returns_empty_config_on_non_dict_response(proxy_cls: type) -> None:
    """Both proxies return an empty dict for a non-dict RPC response."""
    proxy = _make_proxy(proxy_cls, _make_rpc_client("not-a-dict"))

    assert proxy.get_engine_config() == {}


def test_ipc_proxy_returns_empty_config_without_rpc_client() -> None:
    """The IPC proxy returns an empty dict without an RPC client."""
    proxy = _make_proxy(GenerationExecutorProxy, None)

    assert proxy.get_engine_config() == {}


def test_ray_executor_propagates_engine_config_from_rank_zero() -> None:
    """The Ray executor returns the rank-0 engine config."""
    pytest.importorskip("ray")
    from tensorrt_llm.llmapi.engine_client.ray_executor import RayExecutor

    executor = object.__new__(RayExecutor)
    executor.collective_rpc = lambda method, target_ranks=0: [{"enable_chunked_prefill": False}]

    assert executor.get_engine_config() == {"enable_chunked_prefill": False}


def test_ray_executor_returns_empty_config_on_bad_response() -> None:
    """The Ray executor returns an empty dict for a bad collective response."""
    pytest.importorskip("ray")
    from tensorrt_llm.llmapi.engine_client.ray_executor import RayExecutor

    executor = object.__new__(RayExecutor)
    executor.collective_rpc = lambda method, target_ranks=0: []

    assert executor.get_engine_config() == {}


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


def _check(frontend: _FrontendLLM, prompt_len: int, *, is_gen_only: bool = False) -> None:
    frontend._check_arguments(prompt_len, SamplingParams(max_tokens=4), is_gen_only=is_gen_only)


def test_check_arguments_rejects_oversize_prompt() -> None:
    """Chunked prefill off and reuse off rejects an oversize prompt."""
    frontend = _FrontendLLM(enable_chunked_prefill=False, enable_block_reuse=False)

    with pytest.raises(RequestRejectedError, match="should not exceed"):
        _check(frontend, 200)


def test_check_arguments_allows_oversize_prompt_with_block_reuse() -> None:
    """Block reuse on allows an oversize cache-hit prompt.

    SM121 with MLA is the motivating case. Block reuse is on for SM121.
    Chunked prefill is off for SM121. The scheduler subtracts the
    reusable prefix. The frontend must not reject the prompt.
    """
    frontend = _FrontendLLM(enable_chunked_prefill=False, enable_block_reuse=True)

    _check(frontend, 200)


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
        return {"enable_chunked_prefill": False}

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

    def _get_engine_config() -> dict:
        raise RPCError("worker unavailable")

    frontend = _FrontendLLM(
        enable_chunked_prefill=True, executor=SimpleNamespace(get_engine_config=_get_engine_config)
    )

    frontend._sync_effective_llm_args()

    assert frontend.args.enable_chunked_prefill is True
    _check(frontend, 200)


def test_sync_is_noop_without_executor_config_method() -> None:
    """The sync does nothing when the executor has no config method."""
    frontend = _FrontendLLM(enable_chunked_prefill=True, executor=SimpleNamespace())

    frontend._sync_effective_llm_args()

    assert frontend.args.enable_chunked_prefill is True


def test_sync_is_noop_without_executor() -> None:
    """The sync does nothing when no executor exists."""
    frontend = _FrontendLLM(enable_chunked_prefill=True, executor=None)

    frontend._sync_effective_llm_args()

    assert frontend.args.enable_chunked_prefill is True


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

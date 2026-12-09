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
"""Import directions between the engine and its frontend.

The engine is ``tensorrt_llm.executor`` (the engine host) and ``tensorrt_llm._torch``; the frontend
is ``tensorrt_llm.serve``, ``tensorrt_llm.llmapi``, ``tensorrt_llm.grpc`` and
``tensorrt_llm.commands``. The frontend imports the engine, including the requests, responses,
logprobs and queues ``tensorrt_llm.executor`` defines for its clients; the engine does not add new
imports of the frontend. A contract forbids imports by module prefix; the legacy imports that still
predate full separation are tracked explicitly so the baseline only shrinks.
"""

import importlib
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from test_common.serve.layering import (
    Contract,
    build_import_graph,
    check_contracts,
    stale_allowances,
)

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]

_CLIENT = "tensorrt_llm.llmapi.engine_client"
_ENGINE_INTERNALS = (
    *(
        f"tensorrt_llm.executor.{module}"
        for module in (
            "base_worker",
            "ray",
            "rpc_worker",
            "rpc_worker_mixin",
            "worker",
            "worker_process_monitor",
        )
    ),
    # Also forbid importing the worker class through the package-root re-export.
    "tensorrt_llm.executor.GenerationExecutorWorker",
)

# Shared configuration and utility modules still living under tensorrt_llm.llmapi; the engine
# reads them until they move into the engine/contract boundary.
_SHARED_FOR_NOW = (
    "tensorrt_llm.llmapi.llm_args",
    "tensorrt_llm.llmapi.llm_utils",
    "tensorrt_llm.llmapi.tracer",
    "tensorrt_llm.llmapi.utils",
)

# Legacy engine -> frontend imports tracked as a shrinking baseline:
# - GenerationExecutor.create() still lives in tensorrt_llm.executor.executor and constructs
#   GenerationExecutorProxy / GenerationExecutorFrontendProxy from tensorrt_llm.llmapi.engine_client.
# - MPI/startup/load-balance/disagg helpers, tokenizer shim imports, AsyncLLM and
#   executor.result's tracing import predate the boundary split and will be retired in follow-ups.
# - The precompile pool reuses _llmapi_process_guard, PyExecutor starts the OpenEngine node
#   service, and tensorrt_llm._torch.llm keeps the _TorchLLM alias.
_ENGINE_USES_FRONTEND = frozenset(
    {
        # Staged engine_client proxy boundary: factory still lives in executor.executor.
        (
            "tensorrt_llm.executor.executor",
            f"{_CLIENT}.proxy",
            "GenerationExecutorFrontendProxy",
        ),
        ("tensorrt_llm.executor.executor", f"{_CLIENT}.proxy", "GenerationExecutorProxy"),
        # Legacy launch / MPI / startup / load-balance / disagg helpers still under llmapi.
        (
            "tensorrt_llm._torch.attention.backends.fmha.prims_ts_precompile",
            "tensorrt_llm.llmapi._llmapi_process_guard",
            "_child_finished",
        ),
        (
            "tensorrt_llm._torch.attention.backends.fmha.prims_ts_precompile",
            "tensorrt_llm.llmapi._llmapi_process_guard",
            "_cleanup_group",
        ),
        (
            "tensorrt_llm._torch.attention.backends.fmha.prims_ts_precompile",
            "tensorrt_llm.llmapi.mpi_session",
            "split_mpi_env",
        ),
        (
            "tensorrt_llm._torch.pyexecutor.executor_request_queue",
            "tensorrt_llm.llmapi.disagg_utils",
            "get_local_request_id",
        ),
        (
            "tensorrt_llm.executor.base_worker",
            "tensorrt_llm.llmapi._load_balance_env",
            "LAUNCH_QUEUES_ENV",
        ),
        (
            "tensorrt_llm.executor.base_worker",
            "tensorrt_llm.llmapi._load_balance_env",
            "configure_moe_launch_queues",
        ),
        (
            "tensorrt_llm.executor.base_worker",
            "tensorrt_llm.llmapi._load_balance_env",
            "uses_collective_shutdown",
        ),
        (
            "tensorrt_llm.executor.base_worker",
            "tensorrt_llm.llmapi.startup_checks",
            "no_visible_gpu_error",
        ),
        ("tensorrt_llm.executor.executor", "tensorrt_llm.llmapi.mpi_session", "MpiSession"),
        (
            "tensorrt_llm.executor.executor",
            "tensorrt_llm.llmapi.mpi_session",
            "external_mpi_comm_available",
        ),
        (
            "tensorrt_llm.executor.executor",
            "tensorrt_llm.llmapi.mpi_session",
            "need_spawn_mpi_workers",
        ),
        (
            "tensorrt_llm.executor.ray.executor",
            "tensorrt_llm.llmapi._load_balance_env",
            "uses_collective_shutdown",
        ),
        (
            "tensorrt_llm.executor.ray.gpu_worker",
            "tensorrt_llm.llmapi._load_balance_env",
            "LAUNCH_QUEUES_ENV",
        ),
        (
            "tensorrt_llm.executor.ray.gpu_worker",
            "tensorrt_llm.llmapi._load_balance_env",
            "configure_moe_launch_queues",
        ),
        (
            "tensorrt_llm.executor.ray.gpu_worker",
            "tensorrt_llm.llmapi._load_balance_env",
            "uses_collective_shutdown",
        ),
        (
            "tensorrt_llm.executor.rpc_proxy",
            "tensorrt_llm.llmapi._load_balance_env",
            "uses_collective_shutdown",
        ),
        ("tensorrt_llm.executor.rpc_proxy", "tensorrt_llm.llmapi.mpi_session", "MpiPoolSession"),
        ("tensorrt_llm.executor.rpc_proxy", "tensorrt_llm.llmapi.mpi_session", "MpiSession"),
        (
            "tensorrt_llm.executor.rpc_proxy",
            "tensorrt_llm.llmapi.mpi_session",
            "validate_session_world_size",
        ),
        (
            "tensorrt_llm.executor.rpc_worker",
            "tensorrt_llm.llmapi._load_balance_env",
            "uses_collective_shutdown",
        ),
        ("tensorrt_llm.executor.utils", "tensorrt_llm.llmapi.mpi_session", "MpiCommSession"),
        ("tensorrt_llm.executor.utils", "tensorrt_llm.llmapi.mpi_session", "MpiPoolSession"),
        ("tensorrt_llm.executor.utils", "tensorrt_llm.llmapi.mpi_session", "MpiSession"),
        (
            "tensorrt_llm.executor.utils",
            "tensorrt_llm.llmapi.mpi_session",
            "RemoteMpiCommSessionClient",
        ),
        (
            "tensorrt_llm.executor.worker",
            "tensorrt_llm.llmapi._load_balance_env",
            "LAUNCH_QUEUES_ENV",
        ),
        (
            "tensorrt_llm.executor.worker",
            "tensorrt_llm.llmapi._load_balance_env",
            "configure_moe_launch_queues",
        ),
        (
            "tensorrt_llm.executor.worker",
            "tensorrt_llm.llmapi._load_balance_env",
            "uses_collective_shutdown",
        ),
        (
            "tensorrt_llm.executor.worker",
            "tensorrt_llm.llmapi.mpi_session",
            "set_mpi_session_cpp",
        ),
        # Legacy re-export imports through llmapi / llmapi.tokenizer.
        (
            "tensorrt_llm._torch.modeling_v2.models.kimi_k31.input_processor",
            "tensorrt_llm.llmapi.tokenizer",
            "TransformersTokenizer",
        ),
        (
            "tensorrt_llm._torch.models.checkpoints.mistral.tokenizer",
            "tensorrt_llm.llmapi.tokenizer",
            "TransformersTokenizer",
        ),
        ("tensorrt_llm._torch.models.modeling_mistral", "tensorrt_llm.llmapi", "SamplingParams"),
        (
            "tensorrt_llm._torch.pyexecutor.py_executor",
            "tensorrt_llm.llmapi",
            "DisaggScheduleStyle",
        ),
        (
            "tensorrt_llm._torch.pyexecutor.py_executor_creator",
            "tensorrt_llm.llmapi.tokenizer",
            "TokenizerBase",
        ),
        (
            "tensorrt_llm._torch.pyexecutor.py_executor_creator",
            "tensorrt_llm.llmapi.tokenizer",
            "_llguidance_tokenizer_info",
        ),
        (
            "tensorrt_llm._torch.pyexecutor.py_executor_creator",
            "tensorrt_llm.llmapi.tokenizer",
            "_xgrammar_tokenizer_info",
        ),
        (
            "tensorrt_llm._torch.speculative.ngram",
            "tensorrt_llm.llmapi",
            "NGramDecodingConfig",
        ),
        ("tensorrt_llm.executor.base_worker", "tensorrt_llm.llmapi.tokenizer", "TokenizerBase"),
        ("tensorrt_llm.executor.executor", "tensorrt_llm.llmapi.tokenizer", "TokenizerBase"),
        (
            "tensorrt_llm.executor.postproc_worker",
            "tensorrt_llm.llmapi.tokenizer",
            "TransformersTokenizer",
        ),
        (
            "tensorrt_llm.executor.postproc_worker",
            "tensorrt_llm.llmapi.tokenizer",
            "load_hf_tokenizer",
        ),
        ("tensorrt_llm.executor.ray.gpu_worker", "tensorrt_llm.llmapi.tokenizer", "TokenizerBase"),
        ("tensorrt_llm.executor.rpc_worker", "tensorrt_llm.llmapi.tokenizer", "TokenizerBase"),
        ("tensorrt_llm.executor.worker", "tensorrt_llm.llmapi.tokenizer", "TokenizerBase"),
        # Remaining pre-existing frontend couplings.
        ("tensorrt_llm._torch.async_llm", "tensorrt_llm.llmapi.llm", "LLM"),
        ("tensorrt_llm._torch.llm", "tensorrt_llm.llmapi.llm", "_TorchLLM"),
        (
            "tensorrt_llm._torch.pyexecutor.py_executor_creator",
            "tensorrt_llm.grpc.openengine.node",
            "initialize_node_discovery",
        ),
        ("tensorrt_llm.executor.result", "tensorrt_llm.llmapi", "tracing"),
    }
)

CONTRACTS = (
    Contract(
        name="the engine does not import the frontend",
        importers=("tensorrt_llm.executor", "tensorrt_llm._torch"),
        forbidden=(
            "tensorrt_llm.commands",
            "tensorrt_llm.grpc",
            "tensorrt_llm.llmapi",
            "tensorrt_llm.serve",
        ),
        allowed=_ENGINE_USES_FRONTEND,
        fix=(
            "The frontend (serve, llmapi, grpc, commands) imports the engine, not the other way "
            "round. Put what both use in the engine (tensorrt_llm.executor) or in a module outside "
            "the frontend packages. Each allowed legacy import is listed explicitly: do not add "
            "new entries without a documented reason; delete an entry when its import goes away."
        ),
    ),
    Contract(
        name="serving frontends use only what the engine host defines for its clients",
        importers=("tensorrt_llm.serve", "tensorrt_llm.grpc"),
        forbidden=_ENGINE_INTERNALS,
        fix=(
            "Import requests, responses, logprobs and errors from tensorrt_llm.executor, and "
            "the classic IPC proxy from tensorrt_llm.llmapi.engine_client."
        ),
    ),
    Contract(
        name="the engine client does not import serving code",
        importers=(_CLIENT,),
        forbidden=("tensorrt_llm.serve",),
        fix="Serving code passes its formatters in through PostprocParams.",
    ),
)


def _reads_shared_module(edge) -> bool:
    return any(edge.imported == m or edge.imported.startswith(m + ".") for m in _SHARED_FOR_NOW)


@pytest.fixture(scope="module")
def edges():
    graph = build_import_graph(REPO_ROOT / "tensorrt_llm", "tensorrt_llm")
    return [edge for edge in graph if not _reads_shared_module(edge)]


def test_contracts_hold(edges):
    assert check_contracts(edges, CONTRACTS) == []


def test_no_stale_allowances(edges):
    assert stale_allowances(edges, CONTRACTS) == []


@pytest.mark.parametrize(
    "module",
    [
        "tensorrt_llm.executor.logprobs",
        "tensorrt_llm.llmapi",
        "tensorrt_llm.inputs",
        "tensorrt_llm.commands.serve",
    ],
)
def test_imports_without_library_init(module, tmp_path):
    """Engine-side leaf and frontend entry points import cleanly when library init is skipped.

    Test-list collection sets ``TRT_LLM_NO_LIB_INIT=1`` (alongside ``MPI4PY_RC_INITIALIZE=0`` and
    ``TLLM_DISABLE_MPI=1`` to avoid starting the MPI runtime), skipping the init that loads
    ``tensorrt_llm._torch`` first; each entry point must load without an import cycle on its own.
    """
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        cwd=tmp_path,
        env={
            **os.environ,
            "MPI4PY_RC_INITIALIZE": "0",
            "TRT_LLM_NO_LIB_INIT": "1",
            "TLLM_DISABLE_MPI": "1",
        },
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:]


def test_executor_lazy_exports_and_submodules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every lazy export and submodule on tensorrt_llm.executor resolves via __getattr__."""
    import tensorrt_llm.executor as executor_pkg

    assert set(executor_pkg._LAZY_EXPORTS) == set(executor_pkg.__all__)
    assert set(executor_pkg._LAZY_EXPORTS).issubset(set(dir(executor_pkg)))
    assert set(executor_pkg._LAZY_SUBMODULES).issubset(set(dir(executor_pkg)))

    tracked_names = set(executor_pkg._LAZY_EXPORTS) | set(executor_pkg._LAZY_SUBMODULES)
    initially_absent = {name for name in tracked_names if name not in executor_pkg.__dict__}

    try:
        for name, rel_module in executor_pkg._LAZY_EXPORTS.items():
            # Remove from __dict__ directly so monkeypatch.delattr does not trigger
            # module __getattr__ via hasattr() before our explicit getattr() check.
            monkeypatch.delitem(executor_pkg.__dict__, name, raising=False)
            resolved = getattr(executor_pkg, name)
            assert executor_pkg.__dict__[name] is resolved, name
            expected_mod = importlib.import_module(rel_module, executor_pkg.__name__)
            assert resolved is getattr(expected_mod, name), name

        for submodule in executor_pkg._LAZY_SUBMODULES:
            monkeypatch.delitem(executor_pkg.__dict__, submodule, raising=False)
            resolved = getattr(executor_pkg, submodule)
            expected = importlib.import_module(f".{submodule}", executor_pkg.__name__)
            assert isinstance(resolved, types.ModuleType)
            assert resolved is expected

        with pytest.raises(AttributeError):
            getattr(executor_pkg, "_nonexistent_executor_symbol")

        # A missing attribute in a target module must surface as ImportError, not AttributeError.
        monkeypatch.setitem(executor_pkg._LAZY_EXPORTS, "_missing_from_target", ".utils")
        monkeypatch.delitem(executor_pkg.__dict__, "_missing_from_target", raising=False)
        with pytest.raises(ImportError) as exc_info:
            getattr(executor_pkg, "_missing_from_target")
        assert isinstance(exc_info.value.__cause__, AttributeError)

        # An AttributeError raised while importing a target module must also become ImportError.
        real_import_module = importlib.import_module

        def _raising_import(name: str, package: str | None = None) -> types.ModuleType:
            if name == "._broken_lazy_target":
                raise AttributeError("simulated broken import")
            return real_import_module(name, package)

        monkeypatch.setattr(executor_pkg.importlib, "import_module", _raising_import)
        monkeypatch.setitem(
            executor_pkg._LAZY_EXPORTS, "_broken_lazy_symbol", "._broken_lazy_target"
        )
        monkeypatch.delitem(executor_pkg.__dict__, "_broken_lazy_symbol", raising=False)
        with pytest.raises(ImportError) as import_exc:
            getattr(executor_pkg, "_broken_lazy_symbol")
        assert isinstance(import_exc.value.__cause__, AttributeError)
    finally:
        for name in initially_absent:
            executor_pkg.__dict__.pop(name, None)


def test_relocated_executor_classes_serialization_round_trip() -> None:
    """Classes moved into executor.{logprobs,request,utils} round-trip via BASE_EXAMPLE_CLASSES."""
    from tensorrt_llm.executor.logprobs import Logprob, LogProbsResult
    from tensorrt_llm.executor.request import PostprocArgs, PostprocParams
    from tensorrt_llm.executor.utils import PostprocWorkerConfig, ResponseWrapper
    from tensorrt_llm.llmapi import serialization

    logprob = Logprob(logprob=-0.25, rank=1)
    logprobs_result = LogProbsResult(prompt=[{42: logprob}])
    postproc_args = PostprocArgs(num_prompt_tokens=8, num_prompt_tokens_offset=1)
    postproc_params = PostprocParams(postproc_args=postproc_args)
    worker_cfg = PostprocWorkerConfig(num_postprocess_workers=2, postprocess_tokenizer_dir="/tmp")
    wrapper = ResponseWrapper(
        response=None,
        logprobs=logprobs_result,
        request_perf_metrics={"arrival_time": 1.5},
    )

    for obj in (
        logprob,
        logprobs_result,
        postproc_args,
        postproc_params,
        worker_cfg,
    ):
        restored = serialization.loads(
            serialization.dumps(obj),
            approved_imports=serialization.BASE_EXAMPLE_CLASSES,
        )
        assert type(restored) is type(obj)
        assert restored == obj

    restored_wrapper = serialization.loads(
        serialization.dumps(wrapper),
        approved_imports=serialization.BASE_EXAMPLE_CLASSES,
    )
    assert type(restored_wrapper) is ResponseWrapper
    assert restored_wrapper._response is None
    assert restored_wrapper.logprobs == logprobs_result
    assert restored_wrapper.request_perf_metrics == {"arrival_time": 1.5}

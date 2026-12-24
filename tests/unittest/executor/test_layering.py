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

import ast
import importlib
import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

import pytest
from test_common.serve.layering import (
    Contract,
    build_import_graph,
    check_contracts,
    stale_allowances,
)
from test_common.serve.shims import SCAN_ROOTS, ShimRow, check_identity, find_old_path_imports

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

# Legacy engine -> frontend dependencies. The worker launch paths still use the
# client's result and post-processing classes, and the precompile pool still
# reuses the llmapi process guard.
_ENGINE_USES_FRONTEND = frozenset(
    {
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
        ("tensorrt_llm.executor.base_worker", f"{_CLIENT}.executor", "GenerationExecutor"),
        ("tensorrt_llm.executor.base_worker", f"{_CLIENT}.result", "GenerationResult"),
        ("tensorrt_llm.executor.ray.gpu_worker", f"{_CLIENT}.result", "GenerationResult"),
        ("tensorrt_llm.executor.base_worker", f"{_CLIENT}.postproc_worker", "PostprocWorker"),
        ("tensorrt_llm.executor.rpc_worker_mixin", f"{_CLIENT}.postproc_worker", "PostprocWorker"),
        (
            "tensorrt_llm.executor.rpc_worker_mixin",
            f"{_CLIENT}.postproc_worker",
            "postproc_worker_main",
        ),
        ("tensorrt_llm.executor.worker", f"{_CLIENT}.postproc_worker", "PostprocWorker"),
        ("tensorrt_llm.executor.worker", f"{_CLIENT}.postproc_worker", "postproc_worker_main"),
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
        ("tensorrt_llm.executor.ray.gpu_worker", "tensorrt_llm.llmapi.tokenizer", "TokenizerBase"),
        ("tensorrt_llm.executor.rpc_worker", "tensorrt_llm.llmapi.tokenizer", "TokenizerBase"),
        ("tensorrt_llm.executor.worker", "tensorrt_llm.llmapi.tokenizer", "TokenizerBase"),
        # Remaining pre-existing frontend couplings.
        ("tensorrt_llm._torch.llm", "tensorrt_llm.llmapi.llm", "_TorchLLM"),
        (
            "tensorrt_llm._torch.pyexecutor.py_executor_creator",
            "tensorrt_llm.grpc.openengine.node",
            "initialize_node_discovery",
        ),
    }
)

# Compatibility shims forward from an old path to the new one and therefore cross the layer
# boundary by design; only their exact forwarding imports are allowed here, and
# test_no_old_path_imports below guards against in-repo imports of those shim paths.
_SHIM_ALLOWANCES = frozenset(
    {
        (
            "tensorrt_llm._torch.async_llm",
            "tensorrt_llm.llmapi.async_llm",
            "AsyncLLM",
        ),
        (
            "tensorrt_llm.executor.executor",
            f"{_CLIENT}.executor",
            "CppExecutorError",
        ),
        (
            "tensorrt_llm.executor.executor",
            f"{_CLIENT}.executor",
            "GenerationExecutor",
        ),
        (
            "tensorrt_llm.executor.postproc_worker",
            f"{_CLIENT}.postproc_worker",
            "PostprocWorker",
        ),
        (
            "tensorrt_llm.executor.postproc_worker",
            f"{_CLIENT}.postproc_worker",
            "postproc_worker_main",
        ),
        *(
            (
                "tensorrt_llm.executor.postprocessor_hook",
                f"{_CLIENT}.postprocessor_hook",
                name,
            )
            for name in (
                "PostProcessorHook",
                "PostProcessorHookAction",
                "PostProcessorHookChunk",
                "PostProcessorHookVerdict",
                "apply_post_processor_hook",
                "emit",
                "end_post_processor_hook",
                "load_post_processor_hook",
                "suppress",
                "terminate",
            )
        ),
        (
            "tensorrt_llm.executor.proxy",
            f"{_CLIENT}.proxy",
            "GenerationExecutorFrontendProxy",
        ),
        (
            "tensorrt_llm.executor.proxy",
            f"{_CLIENT}.proxy",
            "GenerationExecutorProxy",
        ),
        (
            "tensorrt_llm.executor.ray.executor",
            f"{_CLIENT}.ray_executor",
            "RayExecutor",
        ),
        *(
            (
                "tensorrt_llm.executor.result",
                f"{_CLIENT}.result",
                name,
            )
            for name in (
                "CompletionOutput",
                "DetokenizedGenerationResultBase",
                "GenerationResult",
                "GenerationResultBase",
                "IterationResult",
                "PostprocWorker",
            )
        ),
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
        allowed=_ENGINE_USES_FRONTEND | _SHIM_ALLOWANCES,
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
        "tensorrt_llm.executor.mpi_session",
        "tensorrt_llm.executor.base_worker",
        "tensorrt_llm.llmapi",
        "tensorrt_llm.llmapi.async_llm",
        "tensorrt_llm.models",
        "tensorrt_llm.models.modeling_utils",
        "tensorrt_llm._torch.peft.lora.config",
        "tensorrt_llm.watermark.config",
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

    assert set(executor_pkg.__all__) == set(executor_pkg._LAZY_EXPORTS) | {
        "GenerationExecutorProxy"
    }
    assert set(executor_pkg._LAZY_EXPORTS).issubset(set(dir(executor_pkg)))
    assert set(executor_pkg._LAZY_SUBMODULES).issubset(set(dir(executor_pkg)))
    assert set(executor_pkg._LAZY_NAMES).issubset(set(dir(executor_pkg)))
    assert set(executor_pkg._FORWARDING_SUBMODULES).issubset(set(dir(executor_pkg)))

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


# ---------------------------------------------------------------------------
# Executor compatibility shims (will be removed in the future)
# ---------------------------------------------------------------------------

_PROXY_NEW = f"{_CLIENT}.proxy"
_PROXY_NAMES = (
    "GenerationExecutorFrontendProxy",
    "GenerationExecutorProxy",
)
_PURE_SHIM_SPECS = (
    (
        "tensorrt_llm._torch.async_llm",
        "tensorrt_llm.llmapi.async_llm",
        ("AsyncLLM",),
    ),
    (
        "tensorrt_llm.executor.executor",
        f"{_CLIENT}.executor",
        ("GenerationExecutor", "CppExecutorError"),
    ),
    (
        "tensorrt_llm.executor.postproc_worker",
        f"{_CLIENT}.postproc_worker",
        (
            "PostprocWorker",
            "PostprocWorkerConfig",
            "PostprocArgs",
            "PostprocParams",
            "postproc_worker_main",
        ),
    ),
    (
        "tensorrt_llm.executor.postprocessor_hook",
        f"{_CLIENT}.postprocessor_hook",
        (
            "PostProcessorHookAction",
            "PostProcessorHookChunk",
            "PostProcessorHookVerdict",
            "PostProcessorHook",
            "emit",
            "suppress",
            "terminate",
            "apply_post_processor_hook",
            "end_post_processor_hook",
            "load_post_processor_hook",
        ),
    ),
    (
        "tensorrt_llm.executor.proxy",
        _PROXY_NEW,
        _PROXY_NAMES,
    ),
    (
        "tensorrt_llm.executor.result",
        f"{_CLIENT}.result",
        (
            "CompletionOutput",
            "GenerationResultBase",
            "DetokenizedGenerationResultBase",
            "GenerationResult",
            "IterationResult",
            "PostprocWorker",
            "Logprob",
            "LogProbsResult",
            "SimpleTokenLogprobs",
            "TokenLogprobs",
            "compute_prompt_logprobs",
            "prompt_logprobs_from_reduced",
            "reduce_prompt_logprobs",
            "get_metrics_dict",
            "EngineDeadError",
            "ResponseWrapper",
        ),
    ),
    (
        "tensorrt_llm.llmapi.mpi_session",
        "tensorrt_llm.executor.mpi_session",
        (
            "MPINodeState",
            "external_mpi_comm_available",
            "need_spawn_mpi_workers",
            "set_mpi_session_cpp",
            "validate_session_world_size",
            "MpiSession",
            "MpiPoolSession",
            "MpiCommSession",
            "RemoteTask",
            "RemoteWorkerDeath",
            "RemoteMpiCommSessionClient",
            "RemoteMpiCommSessionServer",
            "find_free_port",
            "find_free_ipc_addr",
            "get_mpi_world_size",
            "split_mpi_env",
        ),
    ),
)
# Shims requiring optional dependencies (e.g. ray) that are absent in CPU stages:
# guarded by AST-only old-path scans here and runtime-checked in their own stage.
_AST_ONLY_SHIM_MODULES = ("tensorrt_llm.executor.ray.executor",)
_SHIM_ROWS = (
    *(
        ShimRow("tensorrt_llm.executor", name, _PROXY_NEW, retire_in="the future")
        for name in _PROXY_NAMES
    ),
    *(
        ShimRow(old_module, name, new_module, retire_in="the future")
        for old_module, new_module, names in _PURE_SHIM_SPECS
        for name in names
    ),
)
_SHIM_MODULES = tuple(old_module for old_module, _, _ in _PURE_SHIM_SPECS)


def _find_pure_shim_module_imports(
    shim_modules: tuple[str, ...], repo_root: Path, roots: tuple[str, ...] = SCAN_ROOTS
) -> list[str]:
    """Catch bare, relative, wildcard, and literal import_module loads of pure shim modules."""
    banned = set(shim_modules)
    files: list[Path] = []
    for root in roots:
        root_path = repo_root / root
        if root_path.is_file():
            files.append(root_path)
        elif root_path.is_dir():
            files.extend(sorted(root_path.rglob("*.py")))

    problems: list[str] = []
    for path in files:
        text = path.read_text(errors="replace")
        if not any(m.rsplit(".", 1)[-1] in text for m in banned):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        rel = path.relative_to(repo_root)
        parts = list(rel.parts)
        if parts[-1] == "__init__.py":
            file_module = ".".join(parts[:-1])
            package = file_module
        else:
            parts[-1] = parts[-1][: -len(".py")]
            file_module = ".".join(parts)
            package = file_module.rpartition(".")[0]
        if file_module in banned:
            continue

        def _resolve(level: int, module: str | None) -> str | None:
            if level == 0:
                return module
            pkg_parts = package.split(".") if package else []
            if level - 1 > len(pkg_parts):
                return None
            base = pkg_parts[: len(pkg_parts) - (level - 1)]
            if module:
                base.append(module)
            return ".".join(base) if base else None

        hits: set[tuple[int, str]] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == m or alias.name.startswith(m + ".") for m in banned):
                        hits.add((node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                resolved = _resolve(node.level, node.module)
                if resolved is None:
                    continue
                if any(resolved == m or resolved.startswith(m + ".") for m in banned):
                    hits.add((node.lineno, resolved))
                for alias in node.names:
                    candidate = f"{resolved}.{alias.name}"
                    if candidate in banned:
                        hits.add((node.lineno, candidate))
            elif isinstance(node, ast.Call):
                func = node.func
                is_import_module = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "import_module"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "importlib"
                ) or (isinstance(func, ast.Name) and func.id == "import_module")
                if is_import_module and node.args and isinstance(node.args[0], ast.Constant):
                    arg0 = node.args[0].value
                    if isinstance(arg0, str) and any(
                        arg0 == m or arg0.startswith(m + ".") for m in banned
                    ):
                        hits.add((node.lineno, arg0))

        for lineno, module in sorted(hits):
            problems.append(f"{rel}:{lineno} imports pure shim module `{module}`.")
    return problems


def _check_executor_shim_warnings() -> None:
    """Verify each kept executor shim emits its one-shot FutureWarning with the expected text."""
    # Pure shim modules: warn once on fresh import, never on attribute reads.
    for shim_mod_name, new_mod_name, names in _PURE_SHIM_SPECS:
        parent_pkg_name, _, attr_name = shim_mod_name.rpartition(".")
        saved_mod = sys.modules.pop(shim_mod_name, None)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                shim_mod = importlib.import_module(shim_mod_name)
                import_msgs = [
                    str(r.message)
                    for r in caught
                    if issubclass(r.category, FutureWarning)
                    and str(r.message).startswith(f"{shim_mod_name} has moved to ")
                ]
                assert import_msgs == [
                    f"{shim_mod_name} has moved to {new_mod_name} and will be removed in the future."
                ]
                for name in names:
                    before = len(caught)
                    getattr(shim_mod, name)
                    getattr(shim_mod, name)
                    read_msgs = [
                        str(r.message)
                        for r in caught[before:]
                        if issubclass(r.category, FutureWarning)
                        and str(r.message).startswith(f"{shim_mod_name}.{name} has moved to ")
                    ]
                    assert read_msgs == []
        finally:
            if saved_mod is not None:
                sys.modules[shim_mod_name] = saved_mod
                if parent_pkg_name in sys.modules:
                    setattr(sys.modules[parent_pkg_name], attr_name, saved_mod)
            else:
                sys.modules.pop(shim_mod_name, None)
                if parent_pkg_name in sys.modules:
                    vars(sys.modules[parent_pkg_name]).pop(attr_name, None)

    # Package-root lazy names: warn never on package import, once on first read of each name.
    pkg_name = "tensorrt_llm.executor"
    saved_pkg = sys.modules.pop(pkg_name, None)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pkg = importlib.import_module(pkg_name)
            import_msgs = [
                str(r.message)
                for r in caught
                if issubclass(r.category, FutureWarning)
                and str(r.message).startswith(f"{pkg_name} has moved to ")
            ]
            assert import_msgs == []
            for name in _PROXY_NAMES:
                for read_index in (1, 2):
                    before = len(caught)
                    getattr(pkg, name)
                    read_msgs = [
                        str(r.message)
                        for r in caught[before:]
                        if issubclass(r.category, FutureWarning)
                        and str(r.message).startswith(f"{pkg_name}.{name} has moved to ")
                    ]
                    if read_index == 1:
                        assert read_msgs == [
                            f"{pkg_name}.{name} has moved to {_PROXY_NEW} "
                            "and will be removed in the future."
                        ]
                    else:
                        assert read_msgs == []
    finally:
        if saved_pkg is not None:
            sys.modules[pkg_name] = saved_pkg
            if "tensorrt_llm" in sys.modules:
                sys.modules["tensorrt_llm"].executor = saved_pkg


def test_proxy_shim_identity_and_warnings() -> None:
    assert check_identity(_SHIM_ROWS) == []
    _check_executor_shim_warnings()


def test_no_old_path_imports() -> None:
    assert find_old_path_imports(_SHIM_ROWS, REPO_ROOT) == []
    assert _find_pure_shim_module_imports(_SHIM_MODULES + _AST_ONLY_SHIM_MODULES, REPO_ROOT) == []


def test_legacy_executor_submodule_attributes_in_fresh_interpreter(tmp_path) -> None:
    """Fresh imports preserve legacy submodule attribute lookups and _torch->models import order."""
    script = (
        "import importlib, warnings\n"
        "warnings.simplefilter('ignore', FutureWarning)\n"
        "import tensorrt_llm._torch as torch_pkg\n"
        "import tensorrt_llm.models\n"
        "import tensorrt_llm.executor as ex\n"
        "import tensorrt_llm.llmapi as llmapi\n"
        "assert {'llm', 'llm_args', 'llm_utils', 'mm_encoder', 'mpi_session'}.issubset(set(dir(llmapi)))\n"
        "assert {'async_llm', 'llm'}.issubset(set(dir(torch_pkg)))\n"
        "res_cls = ex.result.GenerationResult\n"
        "exec_cls = ex.executor.GenerationExecutor\n"
        "pw_cls = ex.postproc_worker.PostprocWorker\n"
        "hook_cls = ex.postprocessor_hook.PostProcessorHookChunk\n"
        "mpi_cls = llmapi.mpi_session.MpiSession\n"
        "async_cls = torch_pkg.async_llm.AsyncLLM\n"
        "llmapi_llm_mod = llmapi.llm\n"
        "llmapi_args_mod = llmapi.llm_args\n"
        "llmapi_utils_mod = llmapi.llm_utils\n"
        "llmapi_mm_mod = llmapi.mm_encoder\n"
        "torch_llm_mod = torch_pkg.llm\n"
        "from tensorrt_llm.executor.mpi_session import MpiSession\n"
        "from tensorrt_llm.llmapi.async_llm import AsyncLLM\n"
        "from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor\n"
        "from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker\n"
        "from tensorrt_llm.llmapi.engine_client.postprocessor_hook import PostProcessorHookChunk\n"
        "from tensorrt_llm.llmapi.engine_client.result import GenerationResult\n"
        "assert res_cls is GenerationResult\n"
        "assert exec_cls is GenerationExecutor\n"
        "assert pw_cls is PostprocWorker\n"
        "assert hook_cls is PostProcessorHookChunk\n"
        "assert mpi_cls is MpiSession\n"
        "assert async_cls is AsyncLLM\n"
        "assert llmapi_llm_mod is importlib.import_module('tensorrt_llm.llmapi.llm')\n"
        "assert llmapi_args_mod is importlib.import_module('tensorrt_llm.llmapi.llm_args')\n"
        "assert llmapi_utils_mod is importlib.import_module('tensorrt_llm.llmapi.llm_utils')\n"
        "assert llmapi_mm_mod is importlib.import_module('tensorrt_llm.llmapi.mm_encoder')\n"
        "assert torch_llm_mod is importlib.import_module('tensorrt_llm._torch.llm')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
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


def test_star_import_binds_moved_proxy() -> None:
    import tensorrt_llm.executor as executor_pkg

    initially_absent = {name for name in executor_pkg.__all__ if name not in executor_pkg.__dict__}
    had_proxy = "GenerationExecutorProxy" in executor_pkg.__dict__
    saved_proxy = executor_pkg.__dict__.pop("GenerationExecutorProxy", None)
    namespace: dict = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            exec("from tensorrt_llm.executor import *", namespace)
        expected = getattr(importlib.import_module(_PROXY_NEW), "GenerationExecutorProxy")
        assert namespace.get("GenerationExecutorProxy") is expected
    finally:
        for name in initially_absent:
            executor_pkg.__dict__.pop(name, None)
        if had_proxy:
            executor_pkg.__dict__["GenerationExecutorProxy"] = saved_proxy
        else:
            executor_pkg.__dict__.pop("GenerationExecutorProxy", None)


@pytest.mark.parametrize("old_module", _SHIM_MODULES)
def test_forwarding_module_is_a_package_attribute(old_module: str) -> None:
    package_name, _, attribute = old_module.rpartition(".")
    package = importlib.import_module(package_name)
    had_sys = old_module in sys.modules
    saved_sys = sys.modules.pop(old_module, None)
    had_attr = attribute in vars(package)
    saved_attr = vars(package).pop(attribute, None)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            module = getattr(package, attribute)
        assert module is sys.modules[old_module]
    finally:
        if had_sys:
            sys.modules[old_module] = saved_sys
        else:
            sys.modules.pop(old_module, None)
        if had_attr:
            vars(package)[attribute] = saved_attr
        else:
            vars(package).pop(attribute, None)

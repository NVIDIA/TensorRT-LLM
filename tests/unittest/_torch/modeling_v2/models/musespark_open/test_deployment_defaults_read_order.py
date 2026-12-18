# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No deployment-default switch is read before the deployment defaults are applied.

``deployment_defaults.apply`` runs while ``PyTorchModelEngine`` builds the model (``modeling_v2_resolve``). A switch
read earlier in ``_create_py_executor``, or in a constructor called there (``DwdpManager.__init__``), keeps its unset
value and the profile's value is silently ignored (``TRTLLM_DWDP_JIT_FORM_LAYERS`` was). The import-order guard in
``deployment_defaults`` only covers reads at module import; this scan covers the start-up code before the model.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO = next(
    p for p in Path(__file__).resolve().parents if (p / "tensorrt_llm" / "_torch").is_dir()
)
_TORCH = _REPO / "tensorrt_llm" / "_torch"
_DEFAULTS = _TORCH / "_experimental/modeling_v2/models/musespark_open/deployment_defaults.py"
_KEY = re.compile(r"^(MUSESPARK_OPEN|TRTLLM|TLLM)_[A-Z0-9_]+$")


def _profile_keys() -> set[str]:
    keys = set()
    for node in ast.walk(ast.parse(_DEFAULTS.read_text())):
        if isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and _KEY.match(k.value):
                    keys.add(k.value)
    return keys


def _env_reads(nodes, consts: dict[str, str], before: int = 1 << 30) -> dict[str, int]:
    """``os.environ.get / os.getenv / os.environ[...]`` keys read in ``nodes`` above line ``before``."""
    reads = {}
    for node in (n for top in nodes for n in ast.walk(top)):
        if getattr(node, "lineno", before) >= before:
            continue
        arg = None
        if isinstance(node, ast.Call) and node.args:
            f = ast.unparse(node.func)
            if f in ("os.environ.get", "os.getenv", "environ.get", "getenv"):
                arg = node.args[0]
        elif isinstance(node, ast.Subscript) and ast.unparse(node.value) in (
            "os.environ",
            "environ",
        ):
            arg = node.slice
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            reads[arg.value] = node.lineno
        elif isinstance(arg, ast.Name) and arg.id in consts:
            reads[consts[arg.id]] = node.lineno
    return reads


def _module(path: Path):
    tree = ast.parse(path.read_text())
    consts = {
        t.id: n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Constant)
        and isinstance(n.value.value, str)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    return tree, consts


def _function(tree, name: str, cls: str | None = None):
    scope = tree.body
    if cls is not None:
        scope = next(n for n in scope if isinstance(n, ast.ClassDef) and n.name == cls).body
    return next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == name)


def test_no_profile_switch_read_before_the_model_is_built():
    keys = _profile_keys()
    assert "TRTLLM_DWDP_JIT_FORM_LAYERS" in keys and len(keys) > 50

    creator, creator_consts = _module(_TORCH / "pyexecutor/py_executor_creator.py")
    fn = _function(creator, "_create_py_executor")
    model_build = min(
        n.lineno
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "PyTorchModelEngine"
    )
    early = {
        k: f"py_executor_creator.py:{line}"
        for k, line in _env_reads([fn], creator_consts, model_build).items()
    }

    dwdp, dwdp_consts = _module(_TORCH / "pyexecutor/dwdp.py")
    init = _function(dwdp, "__init__", cls="DwdpManager")
    early.update(
        {
            k: f"dwdp.py:{line} (DwdpManager.__init__)"
            for k, line in _env_reads([init], dwdp_consts).items()
        }
    )

    late = {k: where for k, where in early.items() if k in keys}
    assert not late, (
        f"deployment-default switches read before the defaults are applied (their profile value would be "
        f"ignored): {late}; read them after the model is built, or keep them in the role environment"
    )


# Switches the GB300 recipes set in the role environment until they moved into the profiles. Every
# place that names one, with when it runs; a new reader must be added here after checking it runs after
# ``deployment_defaults.apply`` (model build). Module-level readers must also be in ``IMPORT_READERS``, so ``apply``
# refuses to set a switch whose reader was imported first.
_MV = "_torch/_experimental/modeling_v2/models/musespark_open/muse_spark_open_816b_a42b_nvfp4__"
MOVED_READERS: dict[str, set[str]] = {
    "MUSESPARK_OPEN_DEP8_SERVER_ROLE": {  # the targets' weight load (model build) and the executor's runtime
        f"{_MV}sm_103__dwdp/weights.py:placement_file",
        f"{_MV}sm_103__dwdp/weights.py:role",
        f"{_MV}sm_107__dep8/online_eplb.py:config",
        f"{_MV}sm_107__dep8/runtime.py:disagg_ctx_limits",
        f"{_MV}sm_107__dep8/weights.py:placement_file",
        f"{_MV}sm_107__dep8/weights.py:role",
        "_torch/pyexecutor/py_executor.py:PyExecutor._event_loop_wrapper",
        "_torch/pyexecutor/py_executor.py:PyExecutor._init_one_response_gather",
        "_torch/pyexecutor/py_executor.py:one_response_gather_refusal",
    },
    "MUSESPARK_OPEN_DROP_PATHS": {  # the TEP8 target's import, inside ``route``; the sm107 lever table (not on sm103)
        f"{_MV}sm_103__tep8/modeling.py:<module>",
        f"{_MV}sm_107__tep/levers.py:<module>",
    },
    "TLLM_ADP_ERROR_VOTE_GATE": {
        "_torch/disaggregation/orchestration/coordinator.py:DisaggTransferCoordinator.__init__"
    },
    "TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB": {  # the KV cache manager; atrium's rank set-up (both after the model)
        "_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py:_gpu_piece_max_exponent",
        "_torch/pyexecutor/kv_cache/experimental/atrium/adapters/trtllm/connector.py:_setup",
    },
    "TLLM_KV_CACHE_MANAGER_V2_KEY_CHAIN_MEMO": set(),  # C++ only (function-local static, see the C++ check)
    "TLLM_KV_CACHE_MANAGER_V2_LAZY_SLOT_SCRUB": set(),
    "TLLM_KV_CACHE_MANAGER_V2_NATIVE_SWA_PRIORITY": {  # KVCacheManagerV2.__init__ -> _setup_priority_knobs
        "_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py:KVCacheManagerV2._setup_priority_knobs"
    },
    "TLLM_KV_CACHE_MANAGER_V2_STREAM_ORDERED_EVENTS": set(),
    "TRTLLM_ALWAYS_STEP": {"_torch/pyexecutor/py_executor.py:PyExecutor.__init__"},
    "TRTLLM_DFLASH_FIXUP_FAST": {
        "_torch/models/modeling_dflash.py:<module>"
    },  # the drafter's import
    "TRTLLM_KV_HOST_TIER_DROP_PAGE_CACHE": {  # after the KV cache creator (py_executor_creator, after the model)
        "_torch/pyexecutor/kv_cache/host_tier_memory.py:drop_page_cache",
        "_torch/pyexecutor/kv_cache/host_tier_memory.py:drop_page_cache_enabled",
    },
    "TRTLLM_KV_TRANSFER_NUM_THREADS": {
        "_torch/disaggregation/native/transfer.py:<module>"
    },  # the transceiver's import
    "TRTLLM_RELEASE_COMPILE_WORKERS": {  # after warm-up
        "_torch/pyexecutor/compile_worker_release.py:release_compile_workers",
        "_torch/pyexecutor/compile_worker_release.py:release_compile_workers_enabled",
    },
    "TRTLLM_RT_POST_SAME_SLOT_PREP": {
        "_torch/pyexecutor/rt_post_budget.py:<module>"
    },  # imported in PyExecutor.__init__
}
#: the GB300 profile each moved switch is in, per profile (the recipes set it there before)
MOVED_PROFILES: dict[str, set[str]] = {
    "gb300-dwdp-ctx": {
        "MUSESPARK_OPEN_DEP8_SERVER_ROLE",
        "TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB",
        "TLLM_KV_CACHE_MANAGER_V2_KEY_CHAIN_MEMO",
        "TLLM_KV_CACHE_MANAGER_V2_LAZY_SLOT_SCRUB",
        "TLLM_KV_CACHE_MANAGER_V2_NATIVE_SWA_PRIORITY",
        "TLLM_KV_CACHE_MANAGER_V2_STREAM_ORDERED_EVENTS",
        "TRTLLM_KV_HOST_TIER_DROP_PAGE_CACHE",
        "TRTLLM_KV_TRANSFER_NUM_THREADS",
        "TRTLLM_RELEASE_COMPILE_WORKERS",
    },
    "gb300-dep16-gen-b32": {
        "MUSESPARK_OPEN_DEP8_SERVER_ROLE",
        "TLLM_ADP_ERROR_VOTE_GATE",
        "TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB",
        "TLLM_KV_CACHE_MANAGER_V2_LAZY_SLOT_SCRUB",
        "TLLM_KV_CACHE_MANAGER_V2_STREAM_ORDERED_EVENTS",
        "TRTLLM_DFLASH_FIXUP_FAST",
        "TRTLLM_KV_HOST_TIER_DROP_PAGE_CACHE",
        "TRTLLM_RELEASE_COMPILE_WORKERS",
    },
    **{
        f"gb300-tep8-gen-b{cap}-sep": {
            "MUSESPARK_OPEN_DROP_PATHS",
            "TLLM_KV_CACHE_MANAGER_V2_LAZY_SLOT_SCRUB",
            "TRTLLM_ALWAYS_STEP",
            "TRTLLM_RT_POST_SAME_SLOT_PREP",
        }
        for cap in (8, 16, 31, 40)
    },
}


def _sites(keys: set[str]) -> dict[str, set[str]]:
    """``<file>:<scope>`` of every place under tensorrt_llm/ (but the profiles) that names one of ``keys``: a string
    literal, or a module constant holding one (its uses; the assignment and docstrings are not reads)."""
    root = _REPO / "tensorrt_llm"
    out: dict[str, set[str]] = {k: set() for k in keys}
    for path in root.rglob("*.py"):
        if path == _DEFAULTS or "__pycache__" in path.parts:
            continue
        src = path.read_text(errors="replace")
        if not any(k in src for k in keys):
            continue
        tree = ast.parse(src)
        parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}

        def scope(node):
            names = []
            while node in parents:
                node = parents[node]
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.append(node.name)
            return ".".join(reversed(names)) or "<module>"

        skip = {
            id(n.body[0].value)
            for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and n.body
            and isinstance(n.body[0], ast.Expr)
            and isinstance(n.body[0].value, ast.Constant)
        }
        consts = {}
        for n in tree.body:
            if (
                isinstance(n, (ast.Assign, ast.AnnAssign))
                and isinstance(n.value, ast.Constant)
                and n.value.value in keys
            ):
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    if isinstance(t, ast.Name):
                        consts[t.id] = n.value.value
                skip.add(id(n.value))
        rel = path.relative_to(root).as_posix()
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and n.value in keys
                and id(n) not in skip
            ):
                out[n.value].add(f"{rel}:{scope(n)}")
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in consts:
                out[consts[n.id]].add(f"{rel}:{scope(n)}")
    return out


def _defaults_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_deployment_defaults_under_test", _DEFAULTS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # (it imports nothing of tensorrt_llm at module level)
    return mod


def test_the_moved_switches_are_in_their_profiles():
    dd = _defaults_module()
    shapes = {
        "gb300-dwdp-ctx": (1, "ctx", 16, 4, False, False),
        "gb300-dep16-gen-b32": (16, "gen", 32, 1, True, False),
        **{f"gb300-tep8-gen-b{c}-sep": (8, "gen", c, 1, False, True) for c in (8, 16, 31, 40)},
    }
    missing = {}
    for name, (tp, role, mbs, dwdp, adp, sep) in shapes.items():
        switches, got = dd.gb300_profile(tp, role, mbs, dwdp, adp, sep)
        assert got == name
        lost = MOVED_PROFILES[name] - set(switches)
        if lost:
            missing[name] = sorted(lost)
    assert not missing, (
        f"switches the recipes no longer set are missing from their profiles: {missing}"
    )


def test_every_reader_of_a_moved_switch_runs_after_the_defaults():
    found = _sites(set(MOVED_READERS))
    new = {k: sorted(found[k] - v) for k, v in MOVED_READERS.items() if found[k] - v}
    assert not new, (
        f"new readers of switches the deployment defaults set at model build: {new}; check each runs "
        f"after the model is built and add it to MOVED_READERS, or keep the switch in the recipes"
    )
    dd = _defaults_module()
    unguarded = {
        k: s
        for k, sites in found.items()
        for s in sites
        if s.endswith(":<module>")
        and s.split(":")[0][:-3].replace("/", ".")
        not in {m.split("tensorrt_llm.", 1)[1] for m in dd.IMPORT_READERS.get(k, ())}
    }
    assert not unguarded, (
        f"module-level readers missing from IMPORT_READERS (apply would not refuse them): {unguarded}"
    )


def test_no_moved_switch_is_read_when_the_cpp_library_loads():
    """The C++ readers of the moved switches are function-local static variables (first use: the KV cache manager),
    never a namespace-scope initializer that runs when libtensorrt_llm loads
    (``TLLM_KV_CACHE_MANAGER_V2_FAST_PAGES`` is one, so it stays in the recipes)."""
    at_load = {}
    for path in (_REPO / "cpp" / "tensorrt_llm").rglob("*.cpp"):
        text = path.read_text(errors="replace")
        for key in (k for k in MOVED_READERS if f'"{k}"' in text):
            lines = text.splitlines()
            for i, line in enumerate(lines):
                if f'"{key}"' not in line:
                    continue
                # the initializer holding this getenv: the nearest line above that assigns from a lambda / call
                head = next(
                    (
                        lines[j]
                        for j in range(i, max(i - 8, -1), -1)
                        if "= []()" in lines[j] or "= read" in lines[j]
                    ),
                    "",
                )
                if head and not head.startswith((" ", "\t")):
                    at_load.setdefault(key, []).append(f"{path.relative_to(_REPO)}:{i + 1}")
    assert not at_load, (
        f"moved switches read by a C++ namespace-scope initializer (at library load): {at_load}"
    )

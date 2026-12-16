# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PrimTS keeps task scheduling's WorkTileInfo rebind inside its own traces once a model arms the scope.

``arm()`` changes a CUTLASS class for the whole process, so each case runs in its own child process.
"""

import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

pytest.importorskip("cutlass")

# The PrimTS compile entry points the scope must wrap. PrimTS is vendored and these decorators come from
# 3rdparty/vendor_patches/flashinfer-prims-ts.patch, so a re-vendor that regenerates the patch has to keep them.
_SCOPED_COMPILES = {
    "variants/block_sparse/compile.py": {"compile_block_sparse"},
    "compile_cache.py": {"build_and_load_attention_kernel"},
    "variants/context/compile.py": {"get_compiled_context", "get_compiled_paged_context"},
    "variants/decode/launch.py": {"get_compiled_decode"},
    "variants/block_sparse/kernel/inspect.py": {
        "compile_block_sparse_inspection",
        "compile_paged_block_sparse_metadata_inspection",
    },
    "variants/mla_decode/launch.py": {"compile_mla_decode"},
}

_CHILD = """
import json

from tensorrt_llm._torch.attention.backends.prims_ts import _worktile_scope as scope


def same(a, b):
    return all(a[name] is b[name] for name in scope._ATTRS)


original = scope._ORIGINAL
result = {"saw_original": original is not None}
# Stand in for task scheduling's rebind with a distinct WorkTileInfo form, installed globally the way
# the rebind is: CUTLASS releases differ in whether importing task scheduling rebinds at all.
scalar = dict(original, update_from=lambda self, *args, **kwargs: None)
scope._SCALAR = scalar
scope._install(scalar)
result["global_before_arm"] = same(scope._snapshot(), scalar)
result["armed"] = scope.arm()
result["outside_after_arm"] = same(scope._snapshot(), original if result["armed"] else scalar)


@scope.with_scalar_work_tile_info
def traced(depth):
    inside = same(scope._snapshot(), scalar)
    if depth:
        inner = traced(depth - 1)
        return inside and inner and same(scope._snapshot(), scalar)
    return inside


result["inside"] = traced(2)
result["outside_after_trace"] = same(scope._snapshot(), original if result["armed"] else scalar)
print(json.dumps(result))
"""


def test_armed_scope_installs_the_scalar_form_only_while_tracing():
    env = {k: v for k, v in os.environ.items() if k != "TRTLLM_PRIMS_TS_SCOPED_WORKTILE"}
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD], env=env, capture_output=True, text=True, timeout=600
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["armed"]
    # Until armed, the rebind stays global (the behavior without the scope).
    assert result["saw_original"] and result["global_before_arm"]
    assert result["outside_after_arm"]
    # Re-entrant: nested traces see the scalar form, and the originals return after the outermost one.
    assert result["inside"]
    assert result["outside_after_trace"]


def _prims_ts_dir() -> Path:
    # Located without importing tensorrt_llm: the check reads the vendored sources only.
    spec = importlib.util.find_spec("tensorrt_llm")
    return Path(spec.origin).parent / "_torch" / "attention" / "backends" / "prims_ts"


def test_vendored_prims_ts_keeps_the_scope_hunks():
    root = _prims_ts_dir()
    init = ast.parse((root / "__init__.py").read_text())
    first_import = next(n for n in init.body if isinstance(n, (ast.Import, ast.ImportFrom)))
    # The package imports the scope before anything that imports task scheduling.
    assert isinstance(first_import, ast.ImportFrom) and [a.name for a in first_import.names] == [
        "_worktile_scope"
    ]
    for rel, names in _SCOPED_COMPILES.items():
        tree = ast.parse((root / rel).read_text())
        scoped = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and any(
                isinstance(d, ast.Name) and d.id == "with_scalar_work_tile_info"
                for d in node.decorator_list
            )
        }
        assert names <= scoped, f"{rel}: {sorted(names - scoped)} lost @with_scalar_work_tile_info"

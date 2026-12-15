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

import json
from pathlib import Path

import pytest

__extra_import_path__ = ["~/scripts"]
from pyrefly_exclusion import (  # noqa: E402
    exclude_kernel_diagnostic,
    filter_report,
    is_excluded_symbol,
    load_exclusions,
    load_kernel_source,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ('modules = ["grpc", "grpc"]', "duplicate entry in modules"),
        ('module = ["grpc"]', "unknown keys.*: module$"),
    ],
)
def test_invalid_module_exclusions(tmp_path: Path, setting: str, message: str) -> None:
    config = tmp_path / "pyproject.toml"
    config.write_text(f"[tool.pyrefly-exclusions]\nsymbols = []\n{setting}\n")
    with pytest.raises(ValueError, match=message):
        load_exclusions(config)


def test_module_exclusion_filters_only_matching_receivers(tmp_path: Path) -> None:
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.pyrefly-exclusions]\nsymbols = []\nmodules = ["grpc"]\n')
    call = "grpc.aio.StreamStreamCall[object, object]"
    excluded = [
        "grpc.aio.StreamStreamCall",
        call,
        "grpc.aio.StreamStreamCall[list[int | str], object] | None",
    ]
    retained = [
        f"list[{call}]",
        f"{call} | app.Client[int]",
        f"app.Client[{call}]",
        "grpc_tools.Client[int]",
    ]
    errors = [
        {
            "name": "missing-attribute",
            "path": "service.py",
            "concise_description": f"Object of class `{receiver}` has no attribute `missing`",
        }
        for receiver in [*excluded, *retained]
    ]
    raw = tmp_path / "raw.json"
    report = tmp_path / "report.json"
    raw.write_text(json.dumps({"errors": errors}))
    filter_report(raw, report, config, tmp_path, 1, None)
    result = json.loads(report.read_text())
    assert result["excluded_diagnostic_count"] == len(excluded)
    assert result["result"]["errors"] == errors[len(excluded) :]


def test_transformers_exclusions_keep_unrelated_diagnostics() -> None:
    root = Path(__file__).resolve().parents[3]
    symbols, modules = load_exclusions(root / "pyproject.toml")

    def excluded(code: str, description: str) -> bool:
        error = {"name": code, "concise_description": description, "path": "example.py"}
        return is_excluded_symbol(error, symbols, root, {}, modules)

    assert excluded(
        "missing-module-attribute", "Could not import `T5TokenizerFast` from `transformers`"
    )
    assert not excluded("missing-import", "Cannot find module `transformers`")
    assert not excluded(
        "missing-module-attribute", "Could not import `NotARealThing` from `transformers`"
    )
    assert not excluded(
        "missing-argument",
        "Missing argument `pretrained_model_name_or_path` in function "
        "`transformers.configuration_utils.PreTrainedConfig.from_pretrained`",
    )


def test_triton_launch_options(tmp_path: Path) -> None:
    (tmp_path / "kernels.py").write_text("import triton\n@triton.jit\ndef _k(x): pass\n")
    (tmp_path / "calls.py").write_text(
        """import triton
from kernels import _k as imported

@triton.jit
def _k(x):
    pass

def launch(x):
    table = [_k]
    options = {"num_warps": 4}
    _k[(1,)](x, launch_pdl=True)
    _k[(1,)](x, **options)
    _k[(1,)](x, num_warpz=4)
    table[0](x, num_warps=4)
    _k(x, num_warps=4)
    imported[(1,)](x, num_warps=4)
"""
    )
    # Pyrefly 1.4 reports the expanded keyword at the start of **options.
    call = "triton.runtime.jit.JITFunction.__call__"
    for line, column, keyword, target, excluded in [
        (11, 17, "launch_pdl", "_k", True),
        (12, 17, "num_warps", "_k", True),
        (13, 17, "num_warpz", "_k", False),
        (14, 17, "num_warps", call, False),
        (15, 11, "num_warps", call, False),
        (16, 23, "num_warps", "kernels._k", True),
    ]:
        error = {
            "path": "calls.py",
            "name": "unexpected-keyword",
            "line": line,
            "column": column,
            "concise_description": f"Unexpected keyword argument `{keyword}` in function `{target}`",
        }
        assert exclude_kernel_diagnostic(error, tmp_path, load_kernel_source) is excluded, line

        if target == "kernels._k":
            # A local kernel with the same name cannot qualify the imported function.
            (tmp_path / "kernels.py").write_text("def _k(x): pass\n")
            assert not exclude_kernel_diagnostic(error, tmp_path, load_kernel_source)


def test_unbound_names_only_in_jit_bodies(tmp_path: Path) -> None:
    (tmp_path / "example.py").write_text(
        """import triton as tr
from cutlass import cute
from triton.experimental import gluon
from triton.runtime.jit import jit

def stage(**options):
    return tr.jit(**options)

@tr.jit()
def kernel():
    def helper():
        return x
    return x

@cute.kernel
def device():
    return x

@cute.jit
def launch():
    return x

@gluon.jit
def gluon_kernel():
    return x

@jit
def imported():
    return x

@stage()
def wrapped():
    return x

@other.jit
def host():
    return x
"""
    )
    lines = load_kernel_source(tmp_path / "example.py").jit_lines
    assert {13, 17, 21, 25, 29, 33} <= lines
    assert lines.isdisjoint({7, 12, 37})
    error = {"path": "example.py", "name": "unbound-name", "line": 13}
    assert exclude_kernel_diagnostic(error, tmp_path, load_kernel_source)
    assert not exclude_kernel_diagnostic(
        {**error, "name": "unknown-name"}, tmp_path, load_kernel_source
    )

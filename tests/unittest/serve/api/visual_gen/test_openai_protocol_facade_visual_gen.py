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
"""Check that only VisualGen model lookups load the VisualGen protocol module."""

import ast
import importlib
import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

_FACADE_MODULE = "tensorrt_llm.serve.openai_protocol"
_FACADE_PATH = "tensorrt_llm/serve/openai_protocol/__init__.py"
_VISUAL_GEN_MODULE = "tensorrt_llm.serve.openai_protocol.visual_gen"
_VISUAL_GEN_NAMES = (
    "ImageGenerationRequest",
    "ImageEditRequest",
    "ImageObject",
    "ImageGenerationResponse",
    "MediaReferenceItem",
    "VideoGenerationRequest",
    "VideoJob",
    "VideoJobList",
)


def _run_in_fresh_interpreter(code: str) -> dict:
    """Run ``code`` in a new interpreter and return the JSON it prints last."""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, (
        f"the probe interpreter exited with {result.returncode}; stdout tail: "
        f"{result.stdout[-1000:]!r}; stderr tail: {result.stderr[-2000:]!r}"
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_visual_gen_names_map_to_their_module() -> None:
    facade = importlib.import_module(_FACADE_MODULE)
    visual_gen = importlib.import_module(_VISUAL_GEN_MODULE)
    problems = []
    for name in _VISUAL_GEN_NAMES:
        mapped = facade._NAME_TO_MODULE.get(name)
        same_object = getattr(facade, name, None) is getattr(visual_gen, name)
        if mapped != _VISUAL_GEN_MODULE or not same_object:
            problems.append(
                f"{_FACADE_MODULE} must re-export {name} lazily from {_VISUAL_GEN_MODULE}; "
                f"map '{name}' to that module in _NAME_TO_MODULE of {_FACADE_PATH}."
            )
    assert problems == [], "\n".join(problems)


def test_protocol_submodules_do_not_load_visual_gen() -> None:
    out = _run_in_fresh_interpreter(
        f"""
        import json, sys

        target = {_VISUAL_GEN_MODULE!r}
        import tensorrt_llm.serve.openai_protocol as protocol
        loaded_by = []
        for name in sorted(protocol._NAME_TO_MODULE.keys() - set({_VISUAL_GEN_NAMES!r})):
            getattr(protocol, name)
            if target in sys.modules:
                loaded_by.append(name)
                break
        from tensorrt_llm.serve.openai_protocol import ImageGenerationRequest
        print(json.dumps({{"loaded_by": loaded_by, "loaded": target in sys.modules}}))
        """
    )
    assert out["loaded_by"] == []
    assert out["loaded"]


def _resolve(node: ast.ImportFrom, package: str) -> str:
    """The absolute module an ``ImportFrom`` names, relative imports resolved against ``package``."""
    return importlib.util.resolve_name("." * node.level + (node.module or ""), package)


def _under_visual_gen(module: str) -> bool:
    return module == _VISUAL_GEN_MODULE or module.startswith(_VISUAL_GEN_MODULE + ".")


def test_facade_names_visual_gen_only_as_strings() -> None:
    facade = importlib.import_module(_FACADE_MODULE)
    tree = ast.parse(Path(facade.__file__).read_text())
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve(node, _FACADE_MODULE)
            modules = [resolved] + [f"{resolved}.{alias.name}" for alias in node.names]
        else:
            continue
        for module in modules:
            if _under_visual_gen(module):
                problems.append(
                    f"{_FACADE_PATH} imports {module} at line {node.lineno}. The facade may name "
                    "VisualGen modules only as strings in _NAME_TO_MODULE; an import, even under "
                    "TYPE_CHECKING, breaks the VisualGen import isolation that lets CI run only "
                    "VisualGen tests for VisualGen-only changes."
                )
                break
    table_values = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_NAME_TO_MODULE"
            for target in node.targets
        ):
            table_values = {
                id(constant)
                for constant in ast.walk(node.value)
                if isinstance(constant, ast.Constant)
            }
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and node.value == _VISUAL_GEN_MODULE
            and id(node) not in table_values
        ):
            problems.append(
                f"{_FACADE_PATH} names {_VISUAL_GEN_MODULE} at line {node.lineno} outside "
                "_NAME_TO_MODULE; the facade refers to the VisualGen module only as the value of "
                "a row of that table."
            )
    assert problems == [], "\n".join(problems)

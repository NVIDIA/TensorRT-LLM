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

"""Production-artifact checks for the Qwen-Image-2.1 VisualGen example.

These tests intentionally avoid importing the runtime or downloading model
weights.  They keep the example script, checked-in config, documentation, and
VisualGen test-db wiring discoverable as durable production artifacts.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = REPO_ROOT / "examples" / "visual_gen" / "models" / "qwen_image_21.py"
CONFIG = REPO_ROOT / "examples" / "visual_gen" / "configs" / "qwen-image-2.1-bf16-1gpu.yaml"
DOC = REPO_ROOT / "docs" / "source" / "models" / "visual-generation.md"
SUPPORTED_MODELS = REPO_ROOT / "docs" / "source" / "models" / "supported-models.md"
PERF_SANITY = (
    REPO_ROOT / "tests" / "scripts" / "perf-sanity" / "visual_gen" / "qwen_image_21_blackwell.yaml"
)
README = REPO_ROOT / "examples" / "visual_gen" / "README.md"


PROHIBITED_DIFFUSERS_RUNTIME_IMPORTS = {
    "QwenImagePipeline",
    "QwenImageTransformer2DModel",
    "AutoencoderKLQwenImage",
    "QwenImage21Pipeline",
    "QwenImage21Transformer2DModel",
}


def test_qwen_image_21_production_files_are_checked_in() -> None:
    for path in (EXAMPLE, CONFIG, DOC, SUPPORTED_MODELS, PERF_SANITY, README):
        assert path.is_file(), f"missing production artifact: {path.relative_to(REPO_ROOT)}"


def _prohibited_diffusers_imports(source: str) -> set[str]:
    tree = ast.parse(source)
    imported_names: set[str] = set()
    module_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("diffusers"):
            imported_names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("diffusers"):
                    module_aliases.add(alias.asname or alias.name.split(".")[0])
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            root = node.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id in module_aliases:
                imported_names.add(node.attr)
    return imported_names & PROHIBITED_DIFFUSERS_RUNTIME_IMPORTS


def test_qwen_image_21_example_does_not_import_upstream_pipeline_or_transformer() -> None:
    assert not _prohibited_diffusers_imports(EXAMPLE.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "source",
    [
        "from diffusers import QwenImage21Transformer2DModel",
        "from diffusers import QwenImage21Transformer2DModel as Transformer",
        "import diffusers; diffusers.QwenImage21Transformer2DModel()",
        "import diffusers as d; d.QwenImage21Transformer2DModel()",
        "import diffusers.models as m; m.QwenImage21Transformer2DModel()",
    ],
)
def test_import_guard_detects_transformer_aliases(source):
    assert _prohibited_diffusers_imports(source) == {"QwenImage21Transformer2DModel"}


def test_import_guard_allows_reused_components():
    assert not _prohibited_diffusers_imports(
        "from diffusers import AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler"
    )


def test_qwen_image_21_config_records_production_defaults_without_unsupported_keys() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    assert "qwen-image-2.1" in text.lower()
    assert "Qwen/Qwen-Image-2.1" in text
    assert "attention_config:" in text
    assert "parallel_config:" in text
    # Keep checkpoint/download policy out of parser-facing VisualGenArgs YAML.
    assert "checkpoint_policy:" not in text
    assert "allow_download:" not in text


def test_qwen_image_21_docs_include_model_and_feature_scope() -> None:
    for path in (DOC, SUPPORTED_MODELS):
        contents = path.read_text(encoding="utf-8")
        assert "| `Qwen/Qwen-Image-2.1` | Text-to-Image |" in contents
        assert "| **Qwen-Image 2.1** |" in contents


def test_qwen_image_21_perf_sanity_wiring_is_model_specific() -> None:
    text = PERF_SANITY.read_text(encoding="utf-8")
    lower_text = text.lower()
    assert "qwen-image-2.1" in lower_text
    assert "qwen/qwen-image-2.1" in lower_text
    assert "qwen-image-2.1-bf16-1gpu.yaml" in text
    assert "qwen_image_21" in PERF_SANITY.name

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


from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

SCRIPT_DIR = Path(__file__).parent.resolve()
REPO_ROOT = SCRIPT_DIR.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.configs.database.database import (  # noqa: E402
    CURATED_LIST_PATH,
    DATABASE_LIST_PATH,
    PROFILE_DISPLAY_NAMES,
    PROFILE_ORDER,
    CuratedRecipeList,
    CuratedRecipePage,
    RecipeList,
    assign_profile,
)

MODEL_INFO = {
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4": {
        "display_name": "Nemotron v3 Super (NVFP4)",
        "url": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
    },
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4": {
        "display_name": "Nemotron v3 Ultra (NVFP4)",
        "url": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
    },
    "deepseek-ai/DeepSeek-R1-0528": {
        "display_name": "DeepSeek-R1",
        "url": "https://huggingface.co/deepseek-ai/DeepSeek-R1-0528",
    },
    "nvidia/DeepSeek-R1-0528-FP4-v2": {
        "display_name": "DeepSeek-R1 (NVFP4)",
        "url": "https://huggingface.co/nvidia/DeepSeek-R1-0528-FP4-v2",
    },
    "nvidia/DeepSeek-R1-FP4": {
        "display_name": "DeepSeek-R1 (NVFP4)",
        "url": "https://huggingface.co/nvidia/DeepSeek-R1-FP4",
    },
    "nvidia/DeepSeek-R1-FP4-v2": {
        "display_name": "DeepSeek-R1 (NVFP4)",
        "url": "https://huggingface.co/nvidia/DeepSeek-R1-FP4-v2",
    },
    "openai/gpt-oss-120b": {
        "display_name": "gpt-oss-120b",
        "url": "https://huggingface.co/openai/gpt-oss-120b",
    },
    "Qwen/Qwen3-Next-80B-A3B-Thinking": {
        "display_name": "Qwen3-Next-80B",
        "url": "https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking",
    },
    "Qwen/Qwen3.8-2.4T-A95B-FP8": {
        "display_name": "Qwen3.8-2.4T-A95B (FP8)",
        "url": "https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8",
    },
    "Qwen/Qwen3.8-Flash-Next-FP8": {
        "display_name": "Qwen3.8-Flash-Next (FP8)",
        "url": "https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8",
    },
    "nvidia/Qwen3.5-397B-A17B-NVFP4": {
        "display_name": "Qwen3.5-397B-A17B (NVFP4)",
        "url": "https://huggingface.co/nvidia/Qwen3.5-397B-A17B-NVFP4",
    },
    "Qwen/Qwen3-30B-A3B": {
        "display_name": "Qwen3-30B-A3B",
        "url": "https://huggingface.co/Qwen/Qwen3-30B-A3B",
    },
    "nvidia/Llama-3.3-70B-Instruct-FP8": {
        "display_name": "Llama-3.3-70B (FP8)",
        "url": "https://huggingface.co/nvidia/Llama-3.3-70B-Instruct-FP8",
    },
    "nvidia/Llama-4-Scout-17B-16E-Instruct-FP8": {
        "display_name": "Llama 4 Scout (FP8)",
        "url": "https://huggingface.co/nvidia/Llama-4-Scout-17B-16E-Instruct-FP8",
    },
    "moonshotai/Kimi-K3.1-Pro": {
        "display_name": "Kimi K3.1 Pro (MXFP4)",
        "url": "https://huggingface.co/moonshotai/Kimi-K3.1-Pro",
    },
    "nvidia/Kimi-K2-Thinking-NVFP4": {
        "display_name": "Kimi-K2-Thinking (NVFP4)",
        "url": "https://huggingface.co/nvidia/Kimi-K2-Thinking-NVFP4",
    },
    "MiniMaxAI/MiniMax-M3-MXFP8": {
        "display_name": "MiniMax-M3 (MXFP8)",
        "url": "https://huggingface.co/MiniMaxAI/MiniMax-M3-MXFP8",
    },
    "MiniMaxAI/MiniMax-M3.1-Flash": {
        "display_name": "MiniMax-M3.1-Flash (NVFP4)",
        "url": "https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash",
    },
}


@dataclass(frozen=True)
class RecipeRow:
    model: str
    model_display_name: str
    model_url: str
    gpu: str
    num_gpus: int
    isl: int
    osl: int
    concurrency: int
    config_path: str
    gpu_display: str
    performance_profile: str
    command: str
    config_filename: str
    config_github_url: str
    config_raw_url: str
    profile: str | None
    validated_trtllm_commit: str | None
    validated_trtllm_version: str | None


@dataclass(frozen=True)
class CuratedRow:
    model: str
    model_display_name: str
    model_url: str
    scenario: str
    gpu_compatibility: str
    config_path: str
    config_filename: str
    config_github_url: str
    config_raw_url: str
    command: str


@dataclass(frozen=True)
class CuratedPageConfig:
    config_path: str
    config_filename: str
    config_github_url: str
    config_raw_url: str


@dataclass(frozen=True)
class CuratedPageRow:
    """A documented deployment: links to its recipe page and configs, never a command."""

    title: str
    recipe_page: str
    recipe_page_html: str
    recipe_page_github_url: str
    gpu_compatibility: str
    configs: list[CuratedPageConfig]


def _github_url(path: str) -> str:
    return f"https://github.com/NVIDIA/TensorRT-LLM/blob/main/{path}"


def _raw_url(path: str) -> str:
    return f"https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/main/{path}"


def _model_display_and_url(model: str) -> tuple[str, str]:
    if model in MODEL_INFO:
        info = MODEL_INFO[model]
        return info["display_name"], info["url"]
    return model, ""


def _references_repo_relative_path(config_path: str) -> bool:
    """Return True if the config points at another repo file through a relative path.

    Such a path (for example ``moe_config.load_balancer``) is opened relative to the
    working directory, so the serve command has to run from the TensorRT LLM directory.
    """
    try:
        config = yaml.safe_load((REPO_ROOT / config_path).read_text())
    except (OSError, yaml.YAMLError):
        return False

    def walk(node) -> bool:
        if isinstance(node, dict):
            return any(walk(value) for value in node.values())
        if isinstance(node, list):
            return any(walk(item) for item in node)
        if isinstance(node, str) and not os.path.isabs(node):
            return (REPO_ROOT / node).is_file()
        return False

    return walk(config)


def _serve_command(model: str, config_path: str) -> str:
    command = f"trtllm-serve {model} --config ${{TRTLLM_DIR}}/{config_path}"
    if _references_repo_relative_path(config_path):
        command = f'cd "${{TRTLLM_DIR}}" && {command}'
    return command


def build_curated_rows(yaml_path: Path) -> list[CuratedRow]:
    """Parse curated recipe YAML and return CuratedRow entries for JSON serialization."""
    curated_list = CuratedRecipeList.from_yaml(Path(yaml_path))
    rows: list[CuratedRow] = []
    for entry in curated_list:
        if isinstance(entry, CuratedRecipePage) or entry.disagg:
            continue
        model_display_name, model_url = _model_display_and_url(entry.model)
        config_path = entry.config_path
        config_filename = os.path.basename(config_path)
        config_github_url = f"https://github.com/NVIDIA/TensorRT-LLM/blob/main/{config_path}"
        config_raw_url = f"https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/main/{config_path}"
        command = _serve_command(entry.model, config_path)
        rows.append(
            CuratedRow(
                model=entry.model,
                model_display_name=model_display_name,
                model_url=model_url,
                scenario=entry.scenario,
                gpu_compatibility=entry.gpu_compatibility,
                config_path=config_path,
                config_filename=config_filename,
                config_github_url=config_github_url,
                config_raw_url=config_raw_url,
                command=command,
            )
        )
    return rows


def build_curated_pages(
    yaml_path: Path, page_uri: Callable[[str], str] | None = None
) -> list[CuratedPageRow]:
    """Parse curated recipe YAML and return its recipe-page records (no model, no command)."""
    pages: list[CuratedPageRow] = []
    for entry in CuratedRecipeList.from_yaml(Path(yaml_path)):
        if not isinstance(entry, CuratedRecipePage):
            continue
        docname = entry.recipe_page.removeprefix("docs/source/").removesuffix(".md")
        pages.append(
            CuratedPageRow(
                title=entry.title,
                recipe_page=entry.recipe_page,
                recipe_page_html=page_uri(docname) if page_uri else f"{docname}.html",
                recipe_page_github_url=_github_url(entry.recipe_page),
                gpu_compatibility=entry.gpu_compatibility,
                configs=[
                    CuratedPageConfig(
                        config_path=path,
                        config_filename=os.path.basename(path),
                        config_github_url=_github_url(path),
                        config_raw_url=_raw_url(path),
                    )
                    for path in entry.config_paths
                ],
            )
        )
    return pages


def build_rows(yaml_path: Path) -> list[RecipeRow]:
    recipe_list = RecipeList.from_yaml(Path(yaml_path))

    model_groups = defaultdict(lambda: defaultdict(list))
    for recipe in recipe_list:
        key = (recipe.gpu, recipe.num_gpus, recipe.isl, recipe.osl)
        model_groups[recipe.model][key].append(recipe)

    rows: list[RecipeRow] = []

    sorted_models = sorted(model_groups.keys())
    for model in sorted_models:
        subgroups = model_groups[model]
        sorted_keys = sorted(
            subgroups.keys(),
            key=lambda k: (str(k[0]), int(k[1] or 0), int(k[2] or 0), int(k[3] or 0)),
        )

        model_display_name, model_url = _model_display_and_url(model)

        for key in sorted_keys:
            entries = subgroups[key]
            entries.sort(key=lambda x: (x.concurrency, PROFILE_ORDER.get(x.profile, -1)))

            for idx, entry in enumerate(entries):
                gpu = entry.gpu
                num_gpus = entry.num_gpus
                gpu_display = f"{num_gpus}x{gpu}" if num_gpus and num_gpus > 1 else gpu
                isl = entry.isl
                osl = entry.osl
                conc = entry.concurrency
                config_path = entry.config_path

                performance_profile = (
                    PROFILE_DISPLAY_NAMES[entry.profile]
                    if entry.profile
                    else assign_profile(len(entries), idx, conc)
                )

                command = _serve_command(model, config_path)

                config_filename = os.path.basename(config_path)
                config_github_url = (
                    f"https://github.com/NVIDIA/TensorRT-LLM/blob/main/{config_path}"
                )
                config_raw_url = (
                    f"https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/main/{config_path}"
                )

                rows.append(
                    RecipeRow(
                        model=model,
                        model_display_name=model_display_name,
                        model_url=model_url,
                        gpu=gpu,
                        num_gpus=num_gpus,
                        isl=isl,
                        osl=osl,
                        concurrency=conc,
                        config_path=config_path,
                        gpu_display=gpu_display,
                        performance_profile=performance_profile,
                        command=command,
                        config_filename=config_filename,
                        config_github_url=config_github_url,
                        config_raw_url=config_raw_url,
                        profile=entry.profile,
                        validated_trtllm_commit=entry.validated_trtllm_commit,
                        validated_trtllm_version=entry.validated_trtllm_version,
                    )
                )

    return rows


def generate_json(
    yaml_path: Path,
    output_file: Path,
    curated_yaml_path: Path | None = None,
    *,
    page_uri: Callable[[str], str] | None = None,
) -> None:
    rows = build_rows(yaml_path)

    source_path = Path(yaml_path)
    try:
        source = str(source_path.relative_to(REPO_ROOT))
    except ValueError:
        source = str(source_path)

    models = {}
    for row in rows:
        if row.model not in models:
            models[row.model] = {
                "display_name": row.model_display_name,
                "url": row.model_url,
            }

    curated_entries = []
    curated_pages = []
    if curated_yaml_path and curated_yaml_path.exists():
        curated_rows = build_curated_rows(curated_yaml_path)
        curated_entries = [asdict(r) for r in curated_rows]
        curated_pages = [asdict(p) for p in build_curated_pages(curated_yaml_path, page_uri)]
        for crow in curated_rows:
            if crow.model not in models:
                models[crow.model] = {
                    "display_name": crow.model_display_name,
                    "url": crow.model_url,
                }

    payload = {
        "source": source,
        "models": models,
        "entries": [
            {key: value for key, value in asdict(row).items() if value is not None} for row in rows
        ],
        "curated_entries": curated_entries,
        "curated_pages": curated_pages,
    }

    with open(output_file, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    yaml_path = Path(DATABASE_LIST_PATH)
    if not yaml_path.exists():
        print(f"Error: YAML file not found at {yaml_path}", file=sys.stderr)
        sys.exit(1)
    json_output_path = REPO_ROOT / "docs/source/_static/config_db.json"
    curated_path = CURATED_LIST_PATH if CURATED_LIST_PATH.exists() else None
    generate_json(yaml_path, output_file=json_output_path, curated_yaml_path=curated_path)

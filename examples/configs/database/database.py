# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Any, Iterator, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    PositiveInt,
    RootModel,
    Tag,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent.parent.parent
DATABASE_LIST_PATH = Path(__file__).parent / "lookup.yaml"
CURATED_LIST_PATH = Path(__file__).parent.parent / "curated" / "lookup.yaml"

LOW_LATENCY_CONCURRENCY_THRESHOLD = 8
HIGH_THROUGHPUT_CONCURRENCY_THRESHOLD = 32
KEY_PROFILES = {"Min Latency", "Balanced", "Max Throughput"}
PROFILE_DISPLAY_NAMES = {
    "latency": "Min Latency",
    "balanced": "Balanced",
    "throughput": "Max Throughput",
}
PROFILE_ORDER = {profile: idx for idx, profile in enumerate(PROFILE_DISPLAY_NAMES)}
VALIDATED_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
VALIDATED_VERSION_PATTERN = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._+-]*$")
Profile = Literal["latency", "balanced", "throughput"]


def _relative_repo_path(v: str) -> str:
    p = Path(v)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Invalid config path: {v}")
    return v


def _existing_repo_file(value: str) -> str:
    path = _relative_repo_path(value)
    if not (REPO_ROOT / path).is_file():
        raise ValueError(f"Missing recipe file: {path}")
    return path


class CuratedRecipe(BaseModel):
    """A curated (hand-tuned) recipe entry."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(description="HuggingFace model ID")
    arch: str = Field(description="Model architecture class name")
    config_path: str = Field(description="Relative path to YAML config")
    scenario: str = Field(default="", description="Deployment scenario label")
    gpu_compatibility: str = Field(default="Any", description="Compatible GPU families")
    disagg: bool = Field(default=False, description="Requires disaggregated serving")

    @field_validator("config_path")
    @classmethod
    def _validate_config_path(cls, v: str) -> str:
        return _relative_repo_path(v)


class CuratedRecipePage(BaseModel):
    """A curated deployment documented only by its recipe page.

    For a deployment without a public model identifier, or whose launch needs inputs a
    one-line command cannot carry (more checkpoints, scale files, several workers). It names
    no model or architecture and yields no command: the selector links the page and configs.
    """

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, description="Deployment description shown in the selector")
    recipe_page: str = Field(description="Relative path to the docs/source Markdown recipe page")
    config_paths: list[str] = Field(min_length=1, description="Relative paths to the YAML configs")
    gpu_compatibility: str = Field(min_length=1, description="Supported GPUs and topology")

    @field_validator("config_paths")
    @classmethod
    def _validate_config_paths(cls, v: list[str]) -> list[str]:
        return [_existing_repo_file(path) for path in v]

    @field_validator("recipe_page")
    @classmethod
    def _validate_recipe_page(cls, v: str) -> str:
        if not v.startswith("docs/source/") or not v.endswith(".md"):
            raise ValueError(f"recipe_page must be a docs/source/**.md page: {v}")
        return _existing_repo_file(v)


def _curated_kind(entry: Any) -> str:
    if isinstance(entry, dict):
        return "page" if "recipe_page" in entry else "command"
    return "page" if isinstance(entry, CuratedRecipePage) else "command"


CuratedEntry = Annotated[
    Annotated[CuratedRecipe, Tag("command")] | Annotated[CuratedRecipePage, Tag("page")],
    Discriminator(_curated_kind),
]


class CuratedRecipeList(RootModel[list[CuratedEntry]]):
    """Validated list of curated recipe entries: command records and recipe-page records."""

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "CuratedRecipeList":
        """Load and validate curated recipe list from YAML file."""
        try:
            with open(yaml_path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
            return cls(data)
        except Exception as e:
            logger.error("Failed to load curated recipe list from %s: %s", yaml_path, e)
            raise

    def __iter__(self) -> Iterator[CuratedRecipe | CuratedRecipePage]:
        return iter(self.root)

    def __len__(self) -> int:
        return len(self.root)


class Recipe(BaseModel):
    """Recipe record for scenario list."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, description="Model name")
    arch: str = Field(min_length=1, description="Model architecture class name")
    gpu: str = Field(min_length=1, description="GPU name")
    isl: PositiveInt = Field(description="Input sequence length")
    osl: PositiveInt = Field(description="Output sequence length")
    concurrency: PositiveInt = Field(description="Concurrency")
    config_path: str = Field(min_length=1, description="Configuration path")
    num_gpus: PositiveInt = Field(description="Number of GPUs")
    profile: Profile | None = Field(
        default=None,
        description="Profile discriminator used only when the workload key has multiple configs",
    )
    validated_trtllm_commit: str | None = Field(
        default=None,
        description="Full TensorRT-LLM commit SHA against which the recipe was validated",
    )
    validated_trtllm_version: str | None = Field(
        default=None,
        description="TensorRT-LLM release version reported by the validation source",
    )

    @field_validator("validated_trtllm_commit")
    @classmethod
    def _validate_commit(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if not VALIDATED_COMMIT_PATTERN.fullmatch(normalized):
            raise ValueError("validated_trtllm_commit must be a full 40-character Git SHA")
        return normalized

    @field_validator("validated_trtllm_version")
    @classmethod
    def _validate_version(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not VALIDATED_VERSION_PATTERN.fullmatch(normalized):
            raise ValueError("validated_trtllm_version must be a release-tag-safe version")
        return normalized

    @model_validator(mode="after")
    def _validate_provenance_pair(self) -> "Recipe":
        if bool(self.validated_trtllm_commit) != bool(self.validated_trtllm_version):
            raise ValueError(
                "validated_trtllm_commit and validated_trtllm_version must be provided together"
            )
        return self

    def load_config(self) -> dict[str, Any]:
        """Load and return the YAML config at config_path."""
        config_relative_path = Path(self.config_path)
        # Ensure config path is within the repo root
        if config_relative_path.is_absolute() or ".." in config_relative_path.parts:
            raise ValueError(f"Invalid config path: {self.config_path}")
        full_path = REPO_ROOT / self.config_path
        if not full_path.exists():
            raise FileNotFoundError(f"Config not found: {full_path}")
        with open(full_path, encoding="utf-8") as f:
            return yaml.safe_load(f)


class RecipeList(RootModel[list[Recipe]]):
    @model_validator(mode="after")
    def _validate_conflict_profiles(self) -> "RecipeList":
        groups = defaultdict(list)
        for recipe in self.root:
            key = (
                recipe.model,
                recipe.gpu,
                recipe.num_gpus,
                recipe.isl,
                recipe.osl,
                recipe.concurrency,
            )
            groups[key].append(recipe)

        required_profiles = {"latency", "throughput"}
        for key, recipes in groups.items():
            profiles = [recipe.profile for recipe in recipes]
            if len(recipes) == 1:
                if profiles[0] is not None:
                    raise ValueError(f"profile is only allowed for conflicting workload key {key}")
                continue
            profile_set = set(profiles)
            if (
                None in profile_set
                or len(profile_set) != len(profiles)
                or not required_profiles.issubset(profile_set)
            ):
                raise ValueError(
                    "conflicting workload key "
                    f"{key} must have exactly one latency and throughput profile, "
                    "with an optional balanced profile"
                )
        return self

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "RecipeList":
        """Load and validate recipe list from YAML file."""
        with open(yaml_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(data)

    def __iter__(self) -> Iterator[Recipe]:
        return iter(self.root)

    def __len__(self) -> int:
        return len(self.root)


def assign_profile(num_recipes: int, idx: int, concurrency: int) -> str:
    """Assign performance profile to a recipe based on its position in a concurrency-sorted list."""
    if num_recipes == 1:
        if concurrency <= LOW_LATENCY_CONCURRENCY_THRESHOLD:
            return "Low Latency"
        elif concurrency >= HIGH_THROUGHPUT_CONCURRENCY_THRESHOLD:
            return "High Throughput"
        else:
            return "Balanced"
    elif idx == 0:
        return "Min Latency"
    elif idx == num_recipes - 1:
        return "Max Throughput"
    elif idx in ((num_recipes - 1) // 2, num_recipes // 2):
        return "Balanced"
    elif idx < num_recipes // 2:
        return "Low Latency"
    else:
        return "High Throughput"


def select_key_recipes(recipes: list[Recipe]) -> list[tuple[Recipe, str]]:
    """Select key recipes (min latency, balanced, max throughput) from a list of recipes."""
    if not recipes:
        return []

    sorted_recipes = sorted(
        recipes,
        key=lambda r: (r.concurrency, PROFILE_ORDER.get(r.profile, -1)),
    )
    n = len(sorted_recipes)

    result = []
    seen_profiles = set()
    for idx, recipe in enumerate(sorted_recipes):
        profile = assign_profile(n, idx, recipe.concurrency)
        # For n==1, keep whatever profile is assigned
        # For n>=2, only keep key profiles and dedupe (for even n, two indices get "Balanced")
        if n == 1 or (profile in KEY_PROFILES and profile not in seen_profiles):
            result.append((recipe, profile))
            seen_profiles.add(profile)
    return result

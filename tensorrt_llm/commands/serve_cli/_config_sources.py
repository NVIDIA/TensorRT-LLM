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
"""The configuration sources of one trtllm-serve LLM subcommand, with their precedence.

The LLM-serving subcommands use the ``--config`` YAML, CLI flags, and ``--set``
(``serve`` only). ``ConfigSources.resolve()`` applies their precedence:

- a YAML value replaces the CLI-derived value unless the flag was typed on the
  command line;
- inside a nested config, an explicit convenience flag keeps its field
  (``--free_gpu_memory_fraction``, ``--kv_cache_dtype``, ``--video_pruning_rate``,
  ``--telemetry/--no-telemetry``), the YAML's sibling fields stay, and the YAML's
  ``telemetry_config.usage_context`` is dropped; ``hf_revision`` is the YAML
  spelling of ``revision``;
- ``--set`` beats both: it is applied to the YAML first, so that it can replace
  an invalid YAML value before a nested config is built, a top-level ``--set``
  path stops the explicit flag of the same name from protecting its value, and
  it is applied again to the merged result;
- the server-only YAML keys (``_serve_options.yaml_options``) leave the YAML
  before the merge when marked for early extraction. The launcher uses the
  validated values separately.

The merge itself is ``update_llm_args_with_extra_dict``, which ``trtllm-eval``
and ``trtllm-bench`` call directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import click

from tensorrt_llm.commands._config_overrides import (
    ConfigOverride,
    ConfigOverrideError,
    apply_config_overrides,
)
from tensorrt_llm.commands.serve_cli._serve_options import ServeCommand, yaml_options
from tensorrt_llm.llmapi.llm_utils import update_llm_args_with_extra_dict


@dataclass(frozen=True)
class ExtractedServerYaml:
    """Validated early-extracted server-only YAML values and remaining LLM YAML."""

    command: ServeCommand
    server_yaml: Mapping[str, Any]
    """Per early-extracted server YAML key of the subcommand: its validated YAML value, or its default."""
    remaining_yaml: Mapping[str, Any]
    """Copy of the YAML mapping with early-extracted server-only keys removed and any
    early-applied ``--set`` overrides applied."""
    applied_overrides: tuple[ConfigOverride, ...] = ()
    """The ``--set`` overrides already applied to ``remaining_yaml``."""


def extract_server_yaml(
    command: ServeCommand,
    yaml: Mapping[str, Any],
    overrides: Sequence[ConfigOverride] = (),
) -> ExtractedServerYaml:
    """Extract and validate ``command``'s early server-only YAML keys without mutating ``yaml``."""
    remaining = dict(yaml)
    server_yaml: dict[str, Any] = {}
    for option in yaml_options(command):
        if not option.extract_before_merge:
            continue
        key = cast(str, option.yaml_key)  # yaml_options() yields options with a YAML key
        value = remaining.pop(key, option.yaml_default)
        if option.yaml_validator is not None:
            value = option.yaml_validator(value)
        server_yaml[key] = value
    applied_overrides = tuple(overrides)
    if applied_overrides:
        remaining = _apply_overrides(remaining, applied_overrides)
    return ExtractedServerYaml(
        command=command,
        server_yaml=server_yaml,
        remaining_yaml=remaining,
        applied_overrides=applied_overrides,
    )


@dataclass(frozen=True)
class ResolvedConfig:
    """What one invocation's sources resolve to."""

    llm_args: dict[str, Any]
    """A new mapping for the LLM constructor."""
    server_yaml: Mapping[str, Any]
    """Per early-extracted server YAML key of the subcommand: its validated YAML value, or its default."""
    llm_yaml: Mapping[str, Any]
    """The YAML after early extraction, with ``--set`` applied: what the YAML and
    ``--set`` contributed to ``llm_args`` before the merge with the CLI values."""


@dataclass(frozen=True)
class ConfigSources:
    """The configuration sources of one trtllm-serve invocation, with their precedence."""

    command: ServeCommand
    yaml: Mapping[str, Any] | ExtractedServerYaml
    """The parsed ``--config`` mapping (empty when there is none), or an
    ``ExtractedServerYaml`` produced earlier by ``extract_server_yaml()``."""
    cli_llm_args: Mapping[str, Any]
    """The CLI-derived LLM arguments (``get_llm_args``)."""
    cli_explicit: frozenset[str]
    """The Click parameter names typed on the command line (``collect_explicit_cli_keys``)."""
    overrides: tuple[ConfigOverride, ...] = ()
    """The parsed ``--set`` assignments (``serve`` only)."""

    @staticmethod
    def extract_server_yaml(
        command: ServeCommand,
        yaml: Mapping[str, Any],
        overrides: Sequence[ConfigOverride] = (),
    ) -> ExtractedServerYaml:
        """Extract and validate ``command``'s early server-only YAML keys without mutating ``yaml``."""
        return extract_server_yaml(command, yaml, overrides=overrides)

    def resolve(self) -> ResolvedConfig:
        """Apply the precedence and return new mappings."""
        overrides = tuple(self.overrides)
        if isinstance(self.yaml, ExtractedServerYaml):
            if self.yaml.command != self.command:
                raise ValueError(
                    f"ExtractedServerYaml for {self.yaml.command!r} cannot be resolved "
                    f"for {self.command!r}."
                )
            if self.yaml.applied_overrides and self.yaml.applied_overrides != overrides:
                raise ValueError(
                    "ExtractedServerYaml overrides do not match ConfigSources.overrides."
                )
            extracted = self.yaml
            yaml = (
                dict(extracted.remaining_yaml)
                if extracted.applied_overrides
                else _apply_overrides(extracted.remaining_yaml, overrides)
            )
        else:
            extracted = extract_server_yaml(self.command, self.yaml, overrides=overrides)
            yaml = dict(extracted.remaining_yaml)
        server_yaml = dict(extracted.server_yaml)
        explicit = set(self.cli_explicit) - {
            override.path[0] for override in overrides if len(override.path) == 1
        }
        merged = update_llm_args_with_extra_dict(
            dict(self.cli_llm_args), yaml, explicit_cli_keys=explicit
        )
        merged = _apply_overrides(merged, overrides)
        return ResolvedConfig(llm_args=merged, server_yaml=server_yaml, llm_yaml=yaml)


def _apply_overrides(
    config: Mapping[str, Any], overrides: Sequence[ConfigOverride]
) -> dict[str, Any]:
    """Apply ``--set`` to a copy of ``config``; report a failure as a ``--set`` parameter error."""
    try:
        return apply_config_overrides(config, overrides)
    except ConfigOverrideError as error:
        raise click.BadParameter(str(error), param_hint="--set") from error

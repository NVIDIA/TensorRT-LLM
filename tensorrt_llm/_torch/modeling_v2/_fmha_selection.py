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

"""Modeling V2 helpers for binding a target's FMHA library set and selection rules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha
from tensorrt_llm._torch.attention.backends.fmha.selection import FmhaSelectionPolicy, FmhaSelector

DEFAULT_FMHA_RULES_FILENAME = "fmha_rules.json"


@dataclass(frozen=True)
class ModelingV2FmhaConfig:
    """Resolved FMHA candidate library set and selection policy for a Modeling V2 target.

    Unpack :meth:`attention_kwargs` into ``create_attention(...)`` or
    ``TrtllmAttention(...)`` to configure both the candidate library set and
    the rule-driven selector in one step.
    """

    fmha_libs: tuple[str | type[Fmha], ...] | None = None
    fmha_selector: FmhaSelector | None = None
    use_fmha_libs_env: bool = True

    def attention_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments accepted by ``create_attention`` and ``TrtllmAttention``."""
        return {
            "fmha_libs": None if self.fmha_libs is None else list(self.fmha_libs),
            "use_fmha_libs_env": self.use_fmha_libs_env,
            "fmha_selector": self.fmha_selector,
        }


def load_target_fmha_config(
    target_path: str | Path,
    *,
    fmha_libs: Sequence[str | type[Fmha]] | None = None,
    extra_libs: Sequence[str | type[Fmha]] = (),
    rules_filename: str = DEFAULT_FMHA_RULES_FILENAME,
    use_fmha_libs_env: bool = True,
    missing_ok: bool = False,
) -> ModelingV2FmhaConfig:
    """Load a Modeling V2 target's FMHA selection rules and candidate library set.

    Args:
        target_path: Either the target directory containing ``fmha_rules.json``
            (for example ``Path(__file__).resolve().parent``) or a direct path
            to a JSON rule file.
        fmha_libs: Explicit base FMHA candidate list overriding ``policy.fmha_libs``.
            When omitted, ``policy.fmha_libs`` from the rule file is used.
        extra_libs: Target-owned unregistered ``Fmha`` subclasses or library names
            prepended ahead of the resolved base list (deduplicated).
        rules_filename: Rule filename looked up when ``target_path`` is a directory.
        use_fmha_libs_env: Whether ``TLLM_FMHA_LIBS`` environment overrides apply.
        missing_ok: When True, a missing rule file returns a config with
            ``fmha_selector=None`` instead of raising ``FileNotFoundError``.
    """
    resolved = Path(target_path)
    rules_path = resolved / rules_filename if resolved.is_dir() else resolved

    policy: FmhaSelectionPolicy | None = None
    if rules_path.is_file():
        policy = FmhaSelectionPolicy.from_file(rules_path)
    elif not missing_ok:
        raise FileNotFoundError(f"Modeling V2 FMHA rules file not found: {rules_path}")

    base_libs: tuple[str | type[Fmha], ...] | None
    if fmha_libs is not None:
        base_libs = tuple(fmha_libs)
    elif policy is not None and policy.fmha_libs is not None:
        base_libs = tuple(policy.fmha_libs)
    else:
        base_libs = None

    if extra_libs:
        combined: list[str | type[Fmha]] = list(extra_libs)
        if base_libs is not None:
            combined.extend(base_libs)
        deduped = tuple(dict.fromkeys(combined))
    else:
        deduped = base_libs

    return ModelingV2FmhaConfig(
        fmha_libs=deduped,
        fmha_selector=policy,
        use_fmha_libs_env=use_fmha_libs_env,
    )


__all__ = [
    "DEFAULT_FMHA_RULES_FILENAME",
    "ModelingV2FmhaConfig",
    "load_target_fmha_config",
]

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
"""One error for environment variables that a broader switch replaced.

When several environment variables of a feature are folded into one switch, the folded
names are kept only to be refused: setting one, to any non-empty value, raises
``RetiredEnvError`` naming the variable and the switch that replaced it. A configuration
written for the folded names therefore stops at start-up instead of running without them.

The module uses the standard library only, so that host-only code and tests can load it.
"""

from __future__ import annotations

import os
from typing import List, Mapping, Optional, Tuple

__all__ = ["RetiredEnvError", "check_retired_env", "retired_env_set"]


class RetiredEnvError(ValueError):
    """A retired environment variable is set."""


def retired_env_set(
    retired: Mapping[str, str],
    environ: Optional[Mapping[str, str]] = None,
    prefixes: Optional[Mapping[str, str]] = None,
) -> List[Tuple[str, str]]:
    """The retired names set in ``environ``, each with its replacement, sorted by name.

    Args:
        retired: Retired variable name -> what replaced it (a switch and its value).
        environ: The environment to read; ``os.environ`` when None.
        prefixes: Name prefix -> replacement; every set variable under a prefix is retired.

    A variable counts as set when its value is not empty after stripping whitespace.
    """
    environ = os.environ if environ is None else environ
    found = {}
    for name, value in environ.items():
        if not str(value).strip():
            continue
        if name in retired:
            found[name] = retired[name]
            continue
        for prefix, replacement in (prefixes or {}).items():
            if name.startswith(prefix):
                found[name] = replacement
                break
    return sorted(found.items())


def check_retired_env(
    retired: Mapping[str, str],
    environ: Optional[Mapping[str, str]] = None,
    prefixes: Optional[Mapping[str, str]] = None,
    context: str = "",
) -> None:
    """Raise when ``environ`` sets a retired name (see ``retired_env_set``).

    Args:
        retired: Retired variable name -> what replaced it.
        environ: The environment to read; ``os.environ`` when None.
        prefixes: Name prefix -> replacement; every set variable under a prefix is retired.
        context: A prefix for the message, e.g. the component's log tag.

    Raises:
        RetiredEnvError: naming every retired variable that is set and its replacement.
    """
    found = retired_env_set(retired, environ, prefixes)
    if not found:
        return
    lead = f"{context} " if context else ""
    listed = "; ".join(f"{name} is retired: use {replacement}" for name, replacement in found)
    raise RetiredEnvError(f"{lead}retired environment variables are set: {listed}")

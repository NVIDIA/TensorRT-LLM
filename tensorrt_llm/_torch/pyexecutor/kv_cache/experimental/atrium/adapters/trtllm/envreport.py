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
"""The atrium settings in effect in a TensorRT-LLM rank's process: its hello's ``settings``.
Every TRTLLM_ATRIUM_* variable that a module loaded in this process reads, as the package's manifest
lists the readers and their defaults (``env_reads`` of ``atrium/manifest.json``, which a test keeps equal to the
code), maps to [the value in effect, where it came from]:

    env      set in the environment
    default  not set: the code's default, the text the environment would hold (None: no literal one: the code computes
             it, or the variable is off while unset)
    unread   set in the environment, and no module this process loaded reads it (a name this tree does not read, or
             one only another process reads)
    engine   TRTLLM_ATRIUM alone, not set: the engine loaded atrium by its other name (TRTLLM_KV_HOOKS=atrium)

A module loaded after the snapshot is not counted: the snapshot is taken at the first hello, once the rank's code is
up. The service compares these with its profile's ``<role>.rank.*`` values and logs every difference
(service/ranksettings.py); nothing decides on them. A rank built without the engine (the replay's, the tests') reports
none (rankstate.RankConfig.report_settings).
"""

import json
import os
import sys
from typing import Dict, Iterable, List, Mapping, Optional

PREFIX = "TRTLLM_ATRIUM"
#: what the engine reads to load atrium (TensorRT-LLM's kv_hooks preset), and the engine's other name for it
ENGINE_SWITCH, ENGINE_HOOKS = PREFIX, "TRTLLM_KV_HOOKS"
MANIFEST = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "manifest.json")
#: this package's import name; the manifest names the reading modules from ``atrium``
_PKG = __name__.rsplit(".", 3)[0]


def _ours(name: str) -> bool:
    return name == PREFIX or name.startswith(PREFIX + "_")


def env_reads(path: str = MANIFEST) -> Optional[dict]:
    """The manifest's {variable: {reading module: its default}}; None when it cannot be read (every variable set is
    then reported as "env", none as "default")."""
    try:
        with open(path, encoding="utf-8") as f:
            return dict(json.load(f)["env_reads"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


#: (snapshot's ``reads`` not given: the manifest's)
_SHIPPED = object()


def snapshot(environ: Optional[Mapping[str, str]] = None, modules: Optional[Iterable[str]] = None,
             reads=_SHIPPED) -> Dict[str, List[Optional[str]]]:
    """{variable: [value, source]} (the module's docstring) of ``environ`` (default: this process's), the modules
    loaded (default: ``sys.modules``) and the readers (default: the manifest's; None: unknown)."""
    environ = os.environ if environ is None else environ
    loaded = {"atrium" + m[len(_PKG):] if m == _PKG or m.startswith(_PKG + ".") else m
              for m in (sys.modules if modules is None else modules)}
    table = env_reads() if reads is _SHIPPED else reads
    out: Dict[str, List[Optional[str]]] = {}
    for var, readers in sorted((table or {}).items()):
        here = {m: d for m, d in readers.items() if m in loaded}
        if not _ours(var) or not here:
            continue
        if var in environ:
            out[var] = [environ[var], "env"]
        else:
            found = {d for d in here.values() if d is not None}
            out[var] = [found.pop() if len(found) == 1 else None, "default"]
    for var in sorted(environ):
        if _ours(var) and var not in out:
            out[var] = [environ[var], "env" if table is None or var == ENGINE_SWITCH else "unread"]
    if ENGINE_SWITCH not in out and (environ.get(ENGINE_HOOKS) or "").strip() == "atrium":
        out[ENGINE_SWITCH] = ["1", "engine"]
    return out

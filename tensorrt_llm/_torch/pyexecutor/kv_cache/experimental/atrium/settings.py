# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""atrium's settings given as configuration instead of environment variables.

A setting is a key per variable atrium reads: ``stage_gib`` is TRTLLM_ATRIUM_STAGE_GIB, ``metrics`` is ATRIUM_METRICS
(TRTLLM_ATRIUM_<KEY> first, else ATRIUM_<KEY>; the variable's own name is accepted too). A key that names no variable of
``manifest.json`` (``env``: every variable the package reads) is refused. ``apply`` puts the settings into the process
environment, where atrium's modules read them, so it must run before any of them reads one: the TensorRT-LLM adapter
applies the engine's ``kv_hooks_config`` before it imports the rest of atrium (adapters/trtllm/settings.py), the host
daemon its ``--set`` flags before it parses its other flags (hostd/daemon.py).

Precedence: a variable the environment already holds (the override), then the settings, then the defaults given,
then the code's own default where the variable is read. A variable exported empty (``NAME=``) counts as unset: the
settings fill it. Values are written as the environment holds them: a bool as
1 / 0, a list as comma-separated values, anything else as ``str``; give a value as text (``'0.20'``) to keep its form.
"""

import json
import os
from functools import lru_cache
from typing import Dict, Mapping, MutableMapping, Optional, Tuple

__all__ = ["apply", "env_name", "known", "parse_set", "text"]

MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.json")
PREFIXES = ("TRTLLM_ATRIUM_", "ATRIUM_")


@lru_cache(maxsize=1)
def known() -> frozenset:
    """Every variable the package reads (``manifest.json`` ``env``)."""
    with open(MANIFEST, encoding="utf-8") as f:
        return frozenset(json.load(f)["env"])


def env_name(key: str) -> str:
    """The variable a setting key names; ValueError when it names none atrium reads."""
    k = str(key).strip()
    if k in known():
        return k
    for p in PREFIXES:
        if p + k.upper() in known():
            return p + k.upper()
    raise ValueError(f"atrium setting {key!r}: atrium reads no variable {PREFIXES[0]}{k.upper()} or "
                     f"{PREFIXES[1]}{k.upper()} (manifest.json env)")


def text(value) -> str:
    """A value as the environment holds it."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (list, tuple)):
        return ",".join(text(v) for v in value)
    return str(value)


def parse_set(kv: str) -> Tuple[str, str]:
    """``KEY=VALUE`` (a ``--set`` flag) as (key, value)."""
    key, sep, value = str(kv).partition("=")
    if not sep or not key.strip():
        raise ValueError(f"atrium setting {kv!r}: expected KEY=VALUE")
    return key.strip(), value


def apply(settings: Mapping, defaults: Optional[Mapping] = None,
          environ: Optional[MutableMapping] = None) -> Dict[str, Tuple[str, str]]:
    """Put ``settings`` and then ``defaults`` into ``environ`` (default: this process's) where it holds neither:
    {variable: (value in effect, "env" | "config" | "default")} of every variable they name. Refuses an unknown key
    and two keys of one variable."""
    environ = os.environ if environ is None else environ
    out: Dict[str, Tuple[str, str]] = {}
    for source, table in (("config", settings or {}), ("default", defaults or {})):
        named = {}
        for key, value in table.items():
            name = env_name(key)
            if name in named:
                raise ValueError(f"atrium settings {named[name]!r} and {key!r} both name {name}")
            named[name] = key
            if name in out:  # (a default of a variable the settings gave)
                continue
            if environ.get(name, "") != "":  # (exported empty: unset)
                out[name] = (environ[name], "env")
            else:
                environ[name] = text(value)
                out[name] = (environ[name], source)
    return out

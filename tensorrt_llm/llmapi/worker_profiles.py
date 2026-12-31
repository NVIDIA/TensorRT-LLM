# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Named, worker-local execution profiles for disaggregated serving."""

from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import yaml

from tensorrt_llm._errors import ConfigInputError

# Forwarded to every MPI child through LlmArgs.env_overrides. Both initial
# layouts load the full-head checkpoint and prepare the TP2 shards from it.
ATTENTION_LAYOUT_START = "TRTLLM_WORKER_INITIAL_ATTENTION_LAYOUT"

# Captured when converting the HTTP request into the internal request envelope.
worker_assignment: ContextVar[str | None] = ContextVar("worker_assignment", default=None)

WORKER_FIELDS = frozenset(
    {
        "profile_name",
        "alternative",
        "role",
        "server_role",
        "worker_id",
        "model",
        "host",
        "hostname",
        "port",
        "urls",
        "num_instances",
        "router",
        "disagg_cluster",
        "metadata_server_cfg",
        "internal_request_auth_key",
        "runtime_control_api_key",
        "context_servers",
        "generation_servers",
    }
)


@dataclass(frozen=True)
class Alternative:
    name: str
    role: str | None
    llm_args: dict


@dataclass(frozen=True)
class WorkerProfiles:
    initial: str
    alternatives: tuple[Alternative, ...]


def _name(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def pop_worker_profiles(args: dict, source: str | None = None) -> WorkerProfiles | None:
    """Consume control fields before constructing LlmArgs. Resolve paths once."""
    if "profile_name" not in args and "alternative" not in args:
        return None
    initial = _name(args.pop("profile_name", None), "profile_name")
    entries = args.pop("alternative", None)
    if not isinstance(entries, list) or not entries:
        raise ValueError("alternative must be a non-empty list")
    seen = {initial}
    alternatives = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"alternative[{i}] must be a mapping")
        name = _name(entry.get("profile_name"), f"alternative[{i}].profile_name")
        if name in seen:
            raise ValueError(f"Duplicate profile_name {name!r}")
        seen.add(name)
        unknown = entry.keys() - {"profile_name", "role", "llm_args", "config_path"}
        if unknown:
            raise ValueError(f"Profile {name}: unknown fields {unknown}")
        role = entry.get("role")
        if "role" in entry and role not in ("CONTEXT", "GENERATION"):
            raise ValueError(f"Profile {name}: invalid role")
        if ("config_path" in entry) == ("llm_args" in entry):
            raise ValueError(f"Profile {name}: specify exactly one of config_path or llm_args")
        if "config_path" in entry:
            path = Path(_name(entry["config_path"], f"{name}.config_path"))
            if not path.is_absolute():
                if source is None:
                    raise ValueError(
                        f"Profile {name}: config_path must be absolute without a source YAML"
                    )
                path = Path(source).parent / path
            try:
                with path.open(encoding="utf-8") as stream:
                    config = yaml.safe_load(stream)
            except (OSError, yaml.YAMLError) as exc:
                raise ValueError(f"Profile {name}: cannot load {path}") from exc
        else:
            config = entry["llm_args"]
        if not isinstance(config, dict) or not all(isinstance(k, str) for k in config):
            raise ValueError(f"Profile {name}: llm_args must be a mapping with string keys")
        forbidden = WORKER_FIELDS.intersection(config)
        if forbidden:
            raise ValueError(f"Profile {name}: cannot override worker fields {sorted(forbidden)}")
        alternatives.append(Alternative(name, role, deepcopy(config)))
    return WorkerProfiles(initial, tuple(alternatives))


@dataclass(frozen=True)
class ExecutionProfile:
    name: str
    role: str
    enable_attention_dp: bool
    max_batch_size: int
    max_num_tokens: int


def validate_engine_managed_routing(
    profiles: list[ExecutionProfile] | None, *, kv_routing: bool
) -> None:
    """One public route must describe every layout throughout a switch."""
    if not profiles:
        raise ConfigInputError("Engine-managed worker routing requires worker profiles")
    roles = {profile.role for profile in profiles}
    if roles not in ({"CONTEXT"}, {"GENERATION"}):
        raise ConfigInputError(
            "Engine-managed worker routing requires a fixed CONTEXT or GENERATION role"
        )
    if kv_routing:
        raise ConfigInputError(
            "Engine-managed worker routing requires KV events and KV load reporting to be disabled"
        )

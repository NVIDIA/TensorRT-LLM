#!/usr/bin/env python3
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
"""Validate and resolve CI shared cache mounts from shared_cache_registry.yml."""

import argparse
import json
import os
import re
import sys

DEFAULT_REGISTRY_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.pardir,
    "config",
    "shared_cache_registry.yml",
)

MAX_TTL_DAYS_CAP = 30
ALLOWED_HOST_MODES = frozenset({"0700", "0755"})
ALLOWED_PRE_MERGE_MODES = frozenset({"ro", "none"})
ALLOWED_POST_MERGE_MODES = frozenset({"rw", "ro", "none"})
ALLOWED_GC_MODES = frozenset({"ttl", "custom"})

APP_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
REL_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
SAFE_ABS_PATH_RE = re.compile(r"^(/[A-Za-z0-9_][A-Za-z0-9._-]*)+$")
JOB_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]")
TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})

TOP_LEVEL_KEYS = frozenset({"root_subdir", "apps"})
REQUIRED_APP_KEYS = frozenset(
    {
        "name",
        "owner",
        "version",
        "mount_path",
        "host_mode",
        "pre_merge_mode",
        "post_merge_mode",
        "enabled_clusters",
        "quota_gb",
        "max_files",
        "max_ttl_days",
        "gc",
    }
)
OPTIONAL_APP_KEYS = frozenset(
    {
        "local_dir",
        "load_timeout_s",
        "store_timeout_s",
    }
)
ALL_APP_KEYS = REQUIRED_APP_KEYS | OPTIONAL_APP_KEYS


def _is_positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate_rel_path(value, label):
    if not isinstance(value, str) or not value or value.startswith("/"):
        raise ValueError(f"{label}: expected a non-empty relative path")
    parts = value.split("/")
    for part in parts:
        if part in ("", ".", "..") or not REL_SEGMENT_RE.fullmatch(part):
            raise ValueError(f"{label}: invalid path segment {part!r}")
    return "/".join(parts)


def _validate_abs_path(value, prefix, label):
    if not isinstance(value, str) or not SAFE_ABS_PATH_RE.fullmatch(value):
        raise ValueError(f"{label}: expected a safe absolute path, got {value!r}")
    if prefix and not value.startswith(prefix):
        raise ValueError(f"{label}: path must start with {prefix!r}, got {value!r}")
    return value


def _validate_app(app, index, seen_names, seen_mounts):
    where = f"apps[{index}]"
    if not isinstance(app, dict):
        raise ValueError(f"{where}: expected a mapping")

    unknown = sorted(set(app) - ALL_APP_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}")
    missing = sorted(REQUIRED_APP_KEYS - set(app))
    if missing:
        raise ValueError(f"{where}: missing required keys {missing}")

    name = app["name"]
    if not isinstance(name, str) or not APP_NAME_RE.fullmatch(name):
        raise ValueError(f"{where}.name: invalid app name {name!r}")
    if name in seen_names:
        raise ValueError(f"{where}.name: duplicate app name {name!r}")
    seen_names.add(name)

    owner = app["owner"]
    if not isinstance(owner, str) or not owner.strip():
        raise ValueError(f"{where}.owner: expected a non-empty owner")

    version = app["version"]
    if not isinstance(version, str) or ".." in version or not VERSION_RE.fullmatch(version):
        raise ValueError(f"{where}.version: invalid version {version!r}")

    mount_path = _validate_abs_path(app["mount_path"], "/ci-cache/", f"{where}.mount_path")
    if mount_path in seen_mounts:
        raise ValueError(f"{where}.mount_path: duplicate mount path {mount_path!r}")
    seen_mounts.add(mount_path)

    local_dir = app.get("local_dir", "")
    if local_dir:
        _validate_abs_path(local_dir, "/tmp/", f"{where}.local_dir")

    host_mode = app["host_mode"]
    if not isinstance(host_mode, str) or host_mode not in ALLOWED_HOST_MODES:
        raise ValueError(f"{where}.host_mode: must be one of {sorted(ALLOWED_HOST_MODES)}")

    if app["pre_merge_mode"] not in ALLOWED_PRE_MERGE_MODES:
        raise ValueError(
            f"{where}.pre_merge_mode: must be one of {sorted(ALLOWED_PRE_MERGE_MODES)}"
        )
    if app["post_merge_mode"] not in ALLOWED_POST_MERGE_MODES:
        raise ValueError(
            f"{where}.post_merge_mode: must be one of {sorted(ALLOWED_POST_MERGE_MODES)}"
        )

    clusters = app["enabled_clusters"]
    if not isinstance(clusters, list) or not all(
        isinstance(c, str) and REL_SEGMENT_RE.fullmatch(c) for c in clusters
    ):
        raise ValueError(f"{where}.enabled_clusters: expected a list of valid cluster names")

    if not _is_positive_int(app["quota_gb"]):
        raise ValueError(f"{where}.quota_gb: expected a positive integer")
    if not _is_positive_int(app["max_files"]):
        raise ValueError(f"{where}.max_files: expected a positive integer")

    max_ttl_days = app["max_ttl_days"]
    if not _is_positive_int(max_ttl_days) or max_ttl_days > MAX_TTL_DAYS_CAP:
        raise ValueError(f"{where}.max_ttl_days: must be an integer in 1..{MAX_TTL_DAYS_CAP}")

    load_timeout_s = app.get("load_timeout_s", 900)
    store_timeout_s = app.get("store_timeout_s", 1500)
    if not _is_positive_int(load_timeout_s):
        raise ValueError(f"{where}.load_timeout_s: expected a positive integer")
    if not _is_positive_int(store_timeout_s):
        raise ValueError(f"{where}.store_timeout_s: expected a positive integer")

    gc = app["gc"]
    if not isinstance(gc, dict):
        raise ValueError(f"{where}.gc: expected a mapping")
    gc_mode = gc.get("mode")
    if gc_mode not in ALLOWED_GC_MODES:
        raise ValueError(f"{where}.gc.mode: must be one of {sorted(ALLOWED_GC_MODES)}")
    if gc_mode == "custom":
        cmd = gc.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            raise ValueError(f"{where}.gc.command: required for custom GC mode")

    normalized = dict(app)
    normalized["local_dir"] = local_dir
    normalized["load_timeout_s"] = load_timeout_s
    normalized["store_timeout_s"] = store_timeout_s
    return normalized


def load_and_validate_registry(registry_file=DEFAULT_REGISTRY_FILE):
    """Load and validate shared_cache_registry.yml."""
    import yaml

    with open(registry_file, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{registry_file}: expected a top-level mapping")

    unknown = sorted(set(data) - TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(f"{registry_file}: unknown top-level keys {unknown}")
    if "root_subdir" not in data:
        raise ValueError(f"{registry_file}: missing required key 'root_subdir'")

    root_subdir = _validate_rel_path(data["root_subdir"], f"{registry_file}: root_subdir")
    apps = data.get("apps")
    if not isinstance(apps, list):
        raise ValueError(f"{registry_file}: 'apps' must be a list")

    seen_names = set()
    seen_mounts = set()
    validated_apps = [
        _validate_app(app, idx, seen_names, seen_mounts) for idx, app in enumerate(apps)
    ]
    return {"root_subdir": root_subdir, "apps": validated_apps}


def _is_truthy(value):
    return str(value or "").strip().lower() in TRUTHY_VALUES


def resolve_stage_caches(
    registry_file,
    cluster_name,
    scratch_path,
    container_runtime,
    stage_name,
    post_merge_build_number="",
    job_name="",
    infra_dry_run=False,
    disable_shared_cache="",
    disabled_apps="",
):
    """Resolve mounts and environment exports for one Slurm sbatch stage."""
    empty = {"mounts": [], "exports": [], "apps": []}
    if infra_dry_run or _is_truthy(disable_shared_cache):
        return empty
    if str(container_runtime or "").upper() != "ENROOT":
        return empty
    if not cluster_name or not scratch_path:
        return empty

    scratch_clean = scratch_path.rstrip("/")
    if not SAFE_ABS_PATH_RE.fullmatch(scratch_clean):
        raise ValueError(f"unsafe scratch_path: {scratch_path!r}")

    registry = load_and_validate_registry(registry_file)
    disabled_set = {item.strip() for item in str(disabled_apps or "").split(",") if item.strip()}

    build_num = str(post_merge_build_number or "").strip()
    is_post_merge = bool(re.fullmatch(r"\d+", build_num))
    role = "post_merge" if is_post_merge else "pre_merge"

    mounts = []
    app_specs = []
    resolved_apps = []

    for app in registry["apps"]:
        name = app["name"]
        if name in disabled_set or cluster_name not in app["enabled_clusters"]:
            continue
        mode = app["post_merge_mode"] if is_post_merge else app["pre_merge_mode"]
        if mode == "none":
            continue

        host_dir = f"{scratch_clean}/{registry['root_subdir']}/{name}/{app['version']}"
        if not SAFE_ABS_PATH_RE.fullmatch(host_dir):
            raise ValueError(f"unsafe resolved host_dir: {host_dir!r}")

        mount_path = app["mount_path"]
        mount_entry = f"{host_dir}:{mount_path}:ro" if mode == "ro" else f"{host_dir}:{mount_path}"
        mounts.append(mount_entry)

        local_dir = app["local_dir"] or f"/tmp/trtllm_ci_cache_{name}"
        spec = (
            f"{name}:{mount_path}:{local_dir}:{mode}:"
            f"{app['load_timeout_s']}:{app['store_timeout_s']}"
        )
        app_specs.append(spec)
        resolved_apps.append(
            {
                "name": name,
                "host_dir": host_dir,
                "mount_path": mount_path,
                "local_dir": local_dir,
                "mode": mode,
                "load_timeout_s": app["load_timeout_s"],
                "store_timeout_s": app["store_timeout_s"],
            }
        )

    if not mounts:
        return empty

    exports = [
        f"export TRTLLM_SHARED_CACHE_ROLE={role}",
        f"export TRTLLM_SHARED_CACHE_SCOPE={stage_name}",
        f"export TRTLLM_SHARED_CACHE_APPS={','.join(app_specs)}",
    ]

    run_name = ""
    if is_post_merge:
        sanitized_job = JOB_SANITIZE_RE.sub("_", str(job_name or "job"))
        run_name = f"{build_num}-{sanitized_job}"
        exports.append(f"export TRTLLM_SHARED_CACHE_RUN_NAME={run_name}")

    # Emit kernel_cache compatibility variables so PR #23833 clients work directly.
    for app in resolved_apps:
        if app["name"] == "kernel_cache":
            exports.append(f"export TRTLLM_CI_KERNEL_CACHE_STORE={app['mount_path']}")
            exports.append(f"export TRTLLM_CI_KERNEL_CACHE_SCOPE={stage_name}")
            if is_post_merge and app["mode"] == "rw" and run_name:
                exports.append(f"export TRTLLM_CI_KERNEL_CACHE_NAME={run_name}")

    return {"mounts": mounts, "exports": exports, "apps": resolved_apps}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate and resolve CI shared cache registry entries."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate registry YAML schema.")
    p_val.add_argument("--registry", default=DEFAULT_REGISTRY_FILE)

    p_res = sub.add_parser("resolve", help="Resolve mounts and exports for a stage.")
    p_res.add_argument("--registry", default=DEFAULT_REGISTRY_FILE)
    p_res.add_argument("--cluster", required=True)
    p_res.add_argument("--scratch-path", default="")
    p_res.add_argument("--container-runtime", default="ENROOT")
    p_res.add_argument("--stage-name", required=True)
    p_res.add_argument("--post-merge-build-number", default="")
    p_res.add_argument("--job-name", default="")
    p_res.add_argument("--infra-dry-run", action="store_true")
    p_res.add_argument("--disable-shared-cache", default="")
    p_res.add_argument("--disabled-apps", default="")

    args = parser.parse_args(argv)
    if args.command == "validate":
        reg = load_and_validate_registry(args.registry)
        print(json.dumps({"valid": True, "app_count": len(reg["apps"])}))
        return 0

    result = resolve_stage_caches(
        registry_file=args.registry,
        cluster_name=args.cluster,
        scratch_path=args.scratch_path,
        container_runtime=args.container_runtime,
        stage_name=args.stage_name,
        post_merge_build_number=args.post_merge_build_number,
        job_name=args.job_name,
        infra_dry_run=args.infra_dry_run,
        disable_shared_cache=args.disable_shared_cache,
        disabled_apps=args.disabled_apps,
    )
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())

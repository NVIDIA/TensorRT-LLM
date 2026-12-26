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
import base64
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

ROOT = "users/svc_tensorrt/ci_cache"
MOUNT = "/ci-cache/kernel_cache"
SUB_CACHES = (
    "triton",
    "inductor",
    "flashinfer",
    "trtllm_cute_dsl",
    "cuda",
    "trtllm_gen",
    "deep_gemm",
)
LIMITS = {"owner", "quota_gb", "max_files", "idle_ttl_days", "max_ttl_days"}


def _check_limits(policy: dict, cap: int) -> None:
    if not isinstance(policy["owner"], str) or not policy["owner"].strip():
        raise ValueError("Missing owner")
    for key in LIMITS - {"owner"}:
        if type(policy[key]) is not int or policy[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if policy["max_ttl_days"] > cap:
        raise ValueError(f"max_ttl_days exceeds {cap}")


def load_and_validate_registry(registry_file=DEFAULT_REGISTRY_FILE) -> dict:
    """Resolve child policies against their parent. Paths and permissions belong to CI."""
    import yaml

    with open(registry_file, encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict) or set(data) != {"apps"} or not isinstance(data["apps"], list):
        raise ValueError("Expected only an apps list")
    seen = set()
    for app in data["apps"]:
        required = {"name", "version", "owner", "enabled_clusters", "quota_gb", "max_files"}
        if (
            not isinstance(app, dict)
            or not required <= app.keys()
            or app.keys() - required - LIMITS - {"sub_caches"}
        ):
            raise ValueError("Invalid app fields")
        if app["name"] != "kernel_cache" or app["name"] in seen:
            raise ValueError("Unsupported or duplicate app")
        seen.add(app["name"])
        if not isinstance(app["version"], str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_-]*", app["version"]
        ):
            raise ValueError("Invalid version")
        clusters = app["enabled_clusters"]
        if not isinstance(clusters, list) or not all(
            isinstance(c, str) and re.fullmatch(r"[a-z0-9-]+", c) for c in clusters
        ):
            raise ValueError("Invalid enabled_clusters")
        app.setdefault("idle_ttl_days", 10)
        app.setdefault("max_ttl_days", 30)
        _check_limits(app, 30)
        children = app.get("sub_caches", [])
        if not isinstance(children, list):
            raise ValueError("Expected a sub_caches list")
        overrides = {}
        for child in children:
            if not isinstance(child, dict) or child.keys() - LIMITS - {"name", "enabled"}:
                raise ValueError("Invalid sub-cache fields")
            name = child.get("name")
            if (
                name not in SUB_CACHES
                or name in overrides
                or not isinstance(child.get("enabled", True), bool)
            ):
                raise ValueError("Invalid or duplicate sub-cache")
            overrides[name] = child
        defaults = {key: app[key] for key in LIMITS}
        app["sub_caches"] = {}
        for name in SUB_CACHES:
            policy = dict(defaults, enabled=True)
            policy.update(overrides.get(name, {}))
            _check_limits(policy, app["max_ttl_days"])
            app["sub_caches"][name] = policy
    return data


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
) -> dict:
    """Emit data only. Never return shell commands from a PR checkout."""
    if (
        infra_dry_run
        or str(disable_shared_cache).lower() in {"1", "true", "yes", "on"}
        or container_runtime != "ENROOT"
    ):
        return {}
    disabled = {part.strip() for part in disabled_apps.split(",")}
    for app in load_and_validate_registry(registry_file)["apps"]:
        if cluster_name not in app["enabled_clusters"] or app["name"] in disabled:
            continue
        root = scratch_path.rstrip("/")
        if not re.fullmatch(r"(/[A-Za-z0-9_][A-Za-z0-9_.-]*)+", root):
            raise ValueError("Unsafe scratch path")
        for name in SUB_CACHES:
            if f"kernel_cache.{name}" in disabled:
                app["sub_caches"][name]["enabled"] = False
        if not any(c["enabled"] for c in app["sub_caches"].values()):
            return {}
        host = f"{root}/{ROOT}/kernel_cache/{app['version']}"
        request = {
            "api_version": 1,
            "app": app,
            "cluster": cluster_name,
            "stage": stage_name,
            "job": job_name,
            "build": post_merge_build_number,
        }
        return {
            "version": app["version"],
            "mounts": [f"{host}:{MOUNT}:ro"],
            "policy": base64.b64encode(json.dumps(request).encode()).decode(),
        }
    return {}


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

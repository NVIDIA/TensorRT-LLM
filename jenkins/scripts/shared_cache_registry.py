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
"""Validate the registry and select apps for one CI task.

Register supported sub-caches in ADAPTERS. Each shared_cache_adapters/<app>.py
receives load, usage or store and a base64 JSON request in TRTLLM_CACHE_POLICY.
The shared mount is /ci-cache/<app>. After loading, publish .loaded.json under
/tmp/trtllm_shared/<app>/data, even on a cold miss. Each test rank then sources
the optional <app>.sh with that directory as $1. Writers run standalone Python
without the test workspace and require separate authorization in L0_Test.
"""

import argparse
import base64
import fnmatch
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

# Adapter names are fixed by CI. Apps without sub-caches use an empty tuple.
ADAPTERS = {
    "kernel_cache": (
        "triton",
        "inductor",
        "flashinfer",
        "trtllm_cute_dsl",
        "cuda",
        "trtllm_gen",
        "deep_gemm",
    ),
}
LIMITS = {"owner", "quota_gb", "max_files", "idle_ttl_days", "max_ttl_days"}


def _check_limits(policy: dict, cap: int) -> None:
    if not isinstance(policy["owner"], str) or not policy["owner"].strip():
        raise ValueError("Missing owner")
    for key in LIMITS - {"owner"}:
        if type(policy[key]) is not int or policy[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if policy["max_ttl_days"] > cap:
        raise ValueError(f"max_ttl_days exceeds {cap}")


def _check_stages(stages: dict) -> None:
    if not isinstance(stages, dict) or stages.keys() - {"resource", "include", "exclude"}:
        raise ValueError("Invalid stages fields")
    if stages.get("resource", "all") not in ("cpu", "gpu", "all"):
        raise ValueError("Invalid stage resource")
    for key in ("include", "exclude"):
        patterns = stages.get(key, [])
        if not isinstance(patterns, list) or not all(
            isinstance(pattern, str) and pattern.strip() for pattern in patterns
        ):
            raise ValueError(f"Invalid stage {key}")


def _matches(policy: dict, stage: str, resource: str) -> bool:
    stages = policy.get("stages", {})
    return (
        policy.get("enabled", True)
        and stages.get("resource", "all") in ("all", resource)
        and any(fnmatch.fnmatchcase(stage, p) for p in stages.get("include", ["*"]))
        and not any(fnmatch.fnmatchcase(stage, p) for p in stages.get("exclude", []))
    )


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
            or app.keys() - required - LIMITS - {"sub_caches", "stages", "enabled"}
        ):
            raise ValueError("Invalid app fields")
        if not isinstance(app["name"], str) or app["name"] not in ADAPTERS or app["name"] in seen:
            raise ValueError("Unsupported or duplicate app")
        seen.add(app["name"])
        if not isinstance(app.get("enabled", True), bool):
            raise ValueError("Invalid app switch")
        _check_stages(app.get("stages", {}))
        sub_caches = ADAPTERS[app["name"]]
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
            if not isinstance(child, dict) or child.keys() - LIMITS - {"name", "enabled", "stages"}:
                raise ValueError("Invalid sub-cache fields")
            _check_stages(child.get("stages", {}))
            name = child.get("name")
            if (
                name not in sub_caches
                or name in overrides
                or not isinstance(child.get("enabled", True), bool)
            ):
                raise ValueError("Invalid or duplicate sub-cache")
            overrides[name] = child
        defaults = {key: app[key] for key in LIMITS}
        app["sub_caches"] = {}
        for name in sub_caches:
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
    resource,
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
        or resource not in ("cpu", "gpu")
    ):
        return {}
    disabled = {part.strip() for part in disabled_apps.split(",")}
    root = scratch_path.rstrip("/")
    if not re.fullmatch(r"(/[A-Za-z0-9_][A-Za-z0-9_.-]*)+", root):
        raise ValueError("Unsafe scratch path")
    selected = []
    for app in load_and_validate_registry(registry_file)["apps"]:
        name = app["name"]
        if (
            cluster_name not in app["enabled_clusters"]
            or name in disabled
            or not _matches(app, stage_name, resource)
        ):
            continue
        children = app["sub_caches"]
        for child, policy in children.items():
            policy["enabled"] = f"{name}.{child}" not in disabled and _matches(
                policy, stage_name, resource
            )
        if children and not any(c["enabled"] for c in children.values()):
            continue
        request = {
            "api_version": 1,
            "app": app,
            "cluster": cluster_name,
            "stage": stage_name,
            "job": job_name,
            "build": post_merge_build_number,
        }
        selected.append(
            {
                "name": name,
                "version": app["version"],
                "policy": base64.b64encode(json.dumps(request).encode()).decode(),
            }
        )
    return {"apps": selected} if selected else {}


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
    p_res.add_argument("--resource", choices=("cpu", "gpu"), required=True)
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
        resource=args.resource,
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

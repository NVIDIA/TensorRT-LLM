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
"""Upload structured L3 CI execution phase/test timelines to OpenSearch (fail-open)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import socket
import sys
import time
from typing import Any

from open_search_db import PHASE_TIMELINE_PROJECT_NAME, OpenSearchDB

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "build_opensearch_docs",
    "classify_test_category",
    "load_timeline_events",
    "main",
    "normalize_slurm_cluster",
    "upload_phase_timeline",
]

logger = logging.getLogger(__name__)
DEFAULT_BATCH_SIZE = 50
DEFAULT_MAX_UPLOAD_SECONDS = 45.0

_LOGIN_SUFFIX_RE = re.compile(r"-(?:login|vscode|head|fe)-\d+$")


def normalize_slurm_cluster(cluster_name: str, login_host: str = "") -> str:
    """Derive canonical AI Hub cluster name from login hostname without a hardcoded list."""
    host = (login_host or "").strip().lower()
    if host:
        if "draco-oci-iad" in host:
            return "oci-iad-slurm-1"
        short_host = host.split(".", 1)[0]
        derived = _LOGIN_SUFFIX_RE.sub("", short_host)
        if derived and derived != short_host:
            return derived
        return short_host
    return (cluster_name or "").strip()


def classify_test_category(nodeid: str) -> str:
    """Assign a coarse category for stage-level GPU utilization breakdown."""
    lower = nodeid.lower()
    if "test_unittests_v2[" in nodeid or "unittest/" in lower:
        return "unittest_v2"
    if "disaggregated" in lower or "dwdp" in lower:
        return "disagg"
    if "perf/" in lower or "perf_sanity" in lower:
        return "perf"
    if "accuracy/" in lower or "examples/" in lower:
        return "accuracy_e2e"
    return "other"


def load_timeline_events(path: str) -> list[dict[str, Any]]:
    """Load valid JSON-object events from a JSONL file, skipping blank/corrupt lines."""
    if not path or not os.path.isfile(path):
        return []
    events: list[dict[str, Any]] = []
    malformed = 0
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    malformed += 1
                    continue
                if isinstance(record, dict):
                    events.append(record)
                else:
                    malformed += 1
    except OSError as exc:
        logger.warning("[PhaseTimeline] Failed to read %s: %s", path, exc)
        return []
    if malformed:
        logger.warning("[PhaseTimeline] Skipped %d malformed line(s) in %s", malformed, path)
    return events


def _pos_ms(value: Any) -> int | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and int(value) > 0
    ):
        return int(value)
    return None


def _flat_meta(meta: Any) -> dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    return {
        k: v
        for k, v in meta.items()
        if isinstance(k, str) and isinstance(v, (str, int, float, bool))
    }


def build_opensearch_docs(
    events: list[dict[str, Any]],
    *,
    slurm_cluster: str = "",
    slurm_job_id: str = "",
    login_node: str = "",
    job_name: str = "",
    build_id: str = "",
    build_url: str = "",
    stage_name: str = "",
    execution_mode: str = "",
    attempt_tag: str = "",
    pod_name: str = "",
    host_node_name: str = "",
) -> list[dict[str, Any]]:
    """Convert raw timeline JSONL events into flat NVDF OpenSearch documents."""
    mode = str(execution_mode or "").strip().lower()
    stage = str(stage_name or "").strip()
    common: dict[str, Any] = {
        "l_count": 1,
        "s_slurm_cluster": ""
        if mode == "k8s"
        else normalize_slurm_cluster(slurm_cluster, login_node),
        "s_slurm_job_id": "" if mode == "k8s" else str(slurm_job_id or "").strip(),
        "s_login_node": "" if mode == "k8s" else str(login_node or "").strip(),
        "s_job_name": str(job_name or "").strip(),
        "s_build_id": str(build_id or "").strip(),
        "s_build_url": str(build_url or "").strip(),
        "s_stage_name": stage,
        "s_execution_mode": mode,
        "s_attempt_tag": str(attempt_tag or "").strip(),
    }
    if mode == "k8s":
        common["s_pod_name"] = str(pod_name or "").strip()
        common["s_host_node_name"] = str(host_node_name or "").strip()

    docs: list[dict[str, Any]] = []
    for ev in events:
        kind = str(ev.get("kind") or "").strip()
        layer = str(ev.get("layer") or "L3").strip()
        if kind == "phase":
            phase_id = str(ev.get("phase_id") or "").strip()
            start_ms = _pos_ms(ev.get("start_ms")) or _pos_ms(ev.get("ts_ms"))
            end_ms = _pos_ms(ev.get("end_ms")) or start_ms
            if not phase_id or start_ms is None or end_ms is None:
                continue
            docs.append(
                {
                    **common,
                    "ts_created": start_ms,
                    "ts_start_time": start_ms,
                    "ts_end_time": end_ms,
                    "l_duration_ms": max(0, end_ms - start_ms),
                    "b_is_gpu_billed": bool(ev.get("is_gpu_billed", True)),
                    "s_layer": layer,
                    "s_kind": "phase",
                    "s_phase_id": phase_id,
                    "s_category": "phase",
                    "s_name": str(ev.get("label") or phase_id),
                    "s_status": str(ev.get("status") or "COMPLETED"),
                    "flat_meta": _flat_meta(ev.get("meta")),
                }
            )
        elif kind == "test":
            nodeid = str(ev.get("nodeid") or "").strip()
            setup_s = _pos_ms(ev.get("setup_start_ms")) or _pos_ms(ev.get("start_ms"))
            call_s = _pos_ms(ev.get("call_start_ms"))
            td_s = _pos_ms(ev.get("teardown_start_ms"))
            end_ms = _pos_ms(ev.get("end_ms")) or td_s or call_s or setup_s
            if not nodeid or setup_s is None or end_ms is None:
                continue
            raw_att = ev.get("attempt", 1)
            attempt = (
                raw_att
                if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att > 0
                else 1
            )
            docs.append(
                {
                    **common,
                    "ts_created": setup_s,
                    "ts_start_time": setup_s,
                    "ts_end_time": end_ms,
                    "l_duration_ms": max(0, end_ms - setup_s),
                    "l_setup_ms": max(0, (call_s or td_s or end_ms) - setup_s),
                    "l_call_ms": max(0, (td_s or end_ms) - call_s) if call_s is not None else 0,
                    "l_teardown_ms": max(0, end_ms - td_s) if td_s is not None else 0,
                    "l_attempt": attempt,
                    "b_is_gpu_billed": bool(ev.get("is_gpu_billed", True)),
                    "s_layer": layer,
                    "s_kind": "test",
                    "s_phase_id": "test_case",
                    "s_category": str(ev.get("category") or "").strip()
                    or classify_test_category(nodeid),
                    "s_name": nodeid,
                    "s_status": str(ev.get("outcome") or "UNKNOWN").upper(),
                    "flat_meta": _flat_meta(ev.get("meta")),
                }
            )

    if docs:
        OpenSearchDB.add_id_of_json(docs)
    return docs


def upload_phase_timeline(
    timeline_path: str,
    *,
    slurm_cluster: str = "",
    slurm_job_id: str = "",
    login_node: str = "",
    job_name: str = "",
    build_id: str = "",
    build_url: str = "",
    stage_name: str = "",
    execution_mode: str = "",
    attempt_tag: str = "",
    pod_name: str = "",
    host_node_name: str = "",
    project: str = PHASE_TIMELINE_PROJECT_NAME,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_duration_sec: float = DEFAULT_MAX_UPLOAD_SECONDS,
) -> int:
    """Post timeline records from ``timeline_path`` in batches. Never raises.

    ``max_duration_sec`` is checked between batches (an in-flight batch is
    bounded by the caller's shell timeout).
    """
    try:
        docs = build_opensearch_docs(
            load_timeline_events(timeline_path),
            slurm_cluster=slurm_cluster,
            slurm_job_id=slurm_job_id,
            login_node=login_node,
            job_name=job_name,
            build_id=build_id,
            build_url=build_url,
            stage_name=stage_name,
            execution_mode=execution_mode,
            attempt_tag=attempt_tag,
            pod_name=pod_name,
            host_node_name=host_node_name,
        )
        if not docs:
            return 0
        step = max(1, batch_size)
        deadline = time.monotonic() + max(0.0, max_duration_sec)
        uploaded = 0
        for start in range(0, len(docs), step):
            if time.monotonic() >= deadline:
                logger.warning(
                    "[PhaseTimeline] Upload budget (%.1fs) reached after %d/%d docs; stopping early",
                    max_duration_sec,
                    uploaded,
                    len(docs),
                )
                break
            batch = docs[start : start + step]
            if not OpenSearchDB.postToOpenSearchDB(batch, project):
                logger.warning(
                    "[PhaseTimeline] Batch post failed after %d/%d docs; aborting remaining batches",
                    uploaded,
                    len(docs),
                )
                break
            uploaded += len(batch)
        mode = str(execution_mode or "").strip().lower()
        if mode == "k8s":
            logger.info(
                "[PhaseTimeline] Uploaded %d/%d docs (stage=%s mode=k8s pod=%s host=%s project=%s)",
                uploaded,
                len(docs),
                stage_name,
                str(pod_name or "").strip(),
                str(host_node_name or "").strip(),
                project,
            )
        else:
            logger.info(
                "[PhaseTimeline] Uploaded %d/%d docs (stage=%s cluster=%s job=%s project=%s)",
                uploaded,
                len(docs),
                stage_name,
                normalize_slurm_cluster(slurm_cluster, login_node),
                slurm_job_id,
                project,
            )
        return uploaded
    except Exception as exc:  # noqa: BLE001 - telemetry must never fail CI
        logger.warning("[PhaseTimeline] Upload skipped (non-fatal): %s", exc)
        return 0


def _first_env(*names: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def _default_project() -> str:
    explicit = os.getenv("PHASE_TIMELINE_PROJECT", "").strip()
    if explicit:
        return explicit
    hint = f"{os.getenv('JENKINS_URL', '')} {os.getenv('JOB_NAME', '')}".lower()
    if "github-dev" in hint or "sandbox" in hint:
        return ""
    return PHASE_TIMELINE_PROJECT_NAME


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Upload phase_timeline.jsonl to OpenSearch.")
    sub = parser.add_subparsers(dest="command", required=True)
    up = sub.add_parser("upload")
    up.add_argument("--timeline-file", default=os.getenv("PHASE_TIMELINE_FILE", ""))
    up.add_argument("--cluster", default=os.getenv("PHASE_TIMELINE_CLUSTER", ""))
    up.add_argument("--login-host", default=os.getenv("PHASE_TIMELINE_LOGIN_HOST", ""))
    up.add_argument("--slurm-job-id", default=os.getenv("PHASE_TIMELINE_SLURM_JOB_ID", ""))
    up.add_argument("--job-name", default=os.getenv("JOB_NAME", ""))
    up.add_argument("--build-id", default=os.getenv("BUILD_ID", ""))
    up.add_argument("--build-url", default=os.getenv("BUILD_URL", ""))
    up.add_argument("--stage-name", default=os.getenv("PHASE_TIMELINE_STAGE_NAME", ""))
    up.add_argument("--execution-mode", default=os.getenv("PHASE_TIMELINE_EXECUTION_MODE", ""))
    up.add_argument("--attempt-tag", default=os.getenv("PHASE_TIMELINE_ATTEMPT_TAG", ""))
    up.add_argument(
        "--pod-name",
        default=_first_env("PHASE_TIMELINE_POD_NAME", "NODE_NAME", "HOSTNAME")
        or socket.gethostname(),
    )
    up.add_argument(
        "--host-node-name",
        default=_first_env("PHASE_TIMELINE_HOST_NODE_NAME", "HOST_NODE_NAME"),
    )
    up.add_argument("--project", default=_default_project())
    up.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    up.add_argument("--max-duration-sec", type=float, default=DEFAULT_MAX_UPLOAD_SECONDS)
    args = parser.parse_args(argv)
    if args.command == "upload":
        if not args.project:
            logger.info("[PhaseTimeline] Skipping OpenSearch upload on dev/sandbox build")
            return 0
        upload_phase_timeline(
            args.timeline_file,
            slurm_cluster=args.cluster,
            slurm_job_id=args.slurm_job_id,
            login_node=args.login_host,
            job_name=args.job_name,
            build_id=args.build_id,
            build_url=args.build_url,
            stage_name=args.stage_name,
            execution_mode=args.execution_mode,
            attempt_tag=args.attempt_tag,
            pod_name=args.pod_name,
            host_node_name=args.host_node_name,
            project=args.project,
            batch_size=args.batch_size,
            max_duration_sec=args.max_duration_sec,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Temporary Jenkins validation of the compatibility fetch; never selects CI tests."""

import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit

from cbts.command.coverage.selection import artifact


def main() -> None:
    head = os.environ["PROBE_HEAD"]
    base = artifact.merge_base(head)
    if base is None:
        raise SystemExit("Could not resolve the probe PR base")
    db = "d6e5f2af1a57f25c4865f4c39839ebbddc6542f9"
    started = time.monotonic()
    status = artifact._patch_apply_status(
        base,
        head,
        db,
        relevant_paths=["jenkins/scripts/cbts/cbts/command/coverage/selection/artifact.py"],
    )
    result = {
        "head": head,
        "base": base,
        "coverage_commit": db,
        "mirror_host": urlsplit(os.environ[artifact.COVERAGE_GIT_REPO_ENV]).hostname,
        "patch_apply_status": status,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    Path("cbts_fetch_probe.json").write_text(json.dumps(result, indent=2))
    print("CBTS_FETCH_PROBE_RESULT=" + json.dumps(result), flush=True)
    if status == "unknown":
        raise SystemExit("Compatibility probe did not finish")


if __name__ == "__main__":
    main()

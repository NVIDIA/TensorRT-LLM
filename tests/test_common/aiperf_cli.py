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
"""Run benchmark clients with the Hub version that AIPerf requires."""

import json
import os
import subprocess
from pathlib import Path


def with_aiperf(command: list[str]) -> list[str]:
    """Run the client in isolation so its dependencies cannot change the server environment."""
    # Read the mirror URL in the child. It can contain credentials, so keep it out of argv.
    return [
        "env",
        "-u",
        "PYTHONPATH",
        "-u",
        "BASH_ENV",
        "sh",
        "-c",
        'if [ -n "$PIP_INDEX_URL" ]; then export UV_DEFAULT_INDEX="$PIP_INDEX_URL"; fi\nexec "$@"',
        "aiperf",
        "uv",
        "run",
        "--no-project",
        "--isolated",
        "--python",
        "3.12",
        "--with",
        "aiperf==0.8.0",
        "--",
        *command,
    ]


def check_aiperf_example(command: list[str], model_path: str, output_dir: Path) -> None:
    """Run the published client and verify one successful request in its per-request export."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("BASH_ENV", None)
    env["AIPERF_MODEL"] = Path(model_path).name
    env["AIPERF_TOKENIZER_PATH"] = str(model_path)
    env["AIPERF_REQUEST_COUNT"] = "1"
    subprocess.run(
        [
            *command,
            "--artifact-dir",
            str(output_dir),
            "--num-dataset-entries",
            "1",
            "--workers-max",
            "1",
            "--no-server-metrics",
            "--no-gpu-telemetry",
            "--ui",
            "none",
        ],
        env=env,
        timeout=600,
        check=True,
    )
    # AIPerf can exit successfully even when the server rejects a request.
    records = (output_dir / "my_profile_export.jsonl").read_text().splitlines()
    assert len(records) == 1
    record = json.loads(records[0])
    assert not record.get("error") and record["metrics"], record
    assert not record["metadata"].get("was_cancelled")

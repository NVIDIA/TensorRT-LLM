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
"""QA integration tests for LWB multi-workload Pareto and module-probe sweeps."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from .pareto_runner import (
    MODEL_SPECS,
    resolve_model_path,
    select_workloads,
    validate_pareto_payload,
)

RUNNER_SCRIPT = Path(__file__).resolve().parent / "pareto_runner.py"
PARETO_SWEEP_TIMEOUT_S = 45 * 60

PARETO_CASES = [
    pytest.param(
        "glm53",
        "0:45",
        4,
        1,
        id="glm_5_3_flash_nvfp4-full_45l-tp4_ep1",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        "glm53_fp8",
        "full",
        8,
        8,
        id="glm_5_3_fp8-full-tp8_ep8",
        marks=pytest.mark.skip_less_device(8),
    ),
    pytest.param(
        "dsv41",
        "0:40",
        4,
        2,
        id="deepseek_v4_1_flash_nvfp4-full_40l-tp4_ep2",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        "kimi31",
        "0:12",
        4,
        4,
        id="kimi_k3_1_pro-prefix_12l-tp4_ep4",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        "kimi31",
        "0:16",
        4,
        4,
        id="kimi_k3_1_pro-prefix_16l-tp4_ep4",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        "kimi31",
        "0:93",
        8,
        8,
        id="kimi_k3_1_pro-full_93l-tp8_ep8",
        marks=pytest.mark.skip_less_device(8),
    ),
    pytest.param(
        "muse_spark",
        "full",
        4,
        4,
        id="muse_spark_open_816b_nvfp4-full-tp4_ep4",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        "mistral_large4",
        "0:72",
        4,
        4,
        id="mistral_large_4_nvfp4-full_72l-tp4_ep4",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        "qwen4_35b",
        "0:40",
        4,
        1,
        id="qwen4_35b_a3b_nvfp4-full_40l-tp4_ep1",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        "inkling2",
        "0:48",
        4,
        4,
        id="inkling_2_small-full_48l-tp4_ep4",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        "beam",
        "0:52",
        4,
        1,
        id="reflection_beam_nvfp4-full_52l-tp4_ep1",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        "nemotron3_super",
        "full",
        4,
        4,
        id="nemotron_3_super_120b_nvfp4-full-tp4_ep4",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        "nemotron3_ultra",
        "full",
        4,
        4,
        id="nemotron_3_ultra_550b_nvfp4-full-tp4_ep4",
        marks=pytest.mark.skip_less_device(4),
    ),
    pytest.param(
        "nemotron3_nano_30b",
        "full",
        1,
        1,
        id="nemotron_3_nano_30b_nvfp4-full-tp1_ep1",
        marks=pytest.mark.skip_less_device(1),
    ),
    pytest.param(
        "nemotron3_nano_4b",
        "full",
        1,
        1,
        id="nemotron_3_nano_4b_fp8-full-tp1_ep1",
        marks=pytest.mark.skip_less_device(1),
    ),
    pytest.param(
        "nemotron3_nano_omni",
        "full",
        1,
        1,
        id="nemotron_3_nano_omni_30b_nvfp4-full-tp1_ep1",
        marks=pytest.mark.skip_less_device(1),
    ),
    pytest.param(
        "nemotron35_lightning",
        "full",
        1,
        1,
        id="nemotron_3_5_lightning_30b_nvfp4-full-tp1_ep1",
        marks=pytest.mark.skip_less_device(1),
    ),
]


def _output_json_path(tmp_path: Path, model_key: str, layer_window: str, tp: int, ep: int) -> Path:
    out_dir = Path(os.environ.get("LWB_PARETO_OUTPUT_DIR", str(tmp_path)))
    out_dir.mkdir(parents=True, exist_ok=True)
    win_tag = layer_window.replace(":", "_")
    return out_dir / f"lwb_pareto_{model_key}_w{win_tag}_tp{tp}_ep{ep}.json"


@pytest.mark.parametrize("model_key,layer_window,tp,ep", PARETO_CASES)
def test_lwb_pareto_sweep(
    model_key: str,
    layer_window: str,
    tp: int,
    ep: int,
    tmp_path: Path,
) -> None:
    """Run one single-engine Pareto sweep and validate the JSON artifact."""
    spec = MODEL_SPECS[model_key]
    world_size = max(tp, ep)

    model_path = resolve_model_path(spec)
    if not model_path.exists():
        pytest.skip(f"Checkpoint not found at {model_path}.")

    out_json = _output_json_path(tmp_path, model_key, layer_window, tp, ep)
    cmd = [
        sys.executable,
        str(RUNNER_SCRIPT),
        "--model",
        model_key,
        "--model-path",
        str(model_path),
        "--layer-window",
        layer_window,
        "--tp",
        str(tp),
        "--ep",
        str(ep),
        "--output-json",
        str(out_json),
    ]
    autotuner_cache = os.environ.get("TLLM_AUTOTUNER_CACHE_PATH")
    if autotuner_cache:
        cmd.extend(["--autotuner-cache", autotuner_cache])

    if world_size > 1:
        mpirun = shutil.which("mpirun")
        if not mpirun:
            pytest.skip("mpirun is required for multi-GPU LWB Pareto sweeps.")
        cmd = [mpirun, "--allow-run-as-root", "-n", str(world_size), *cmd]

    env = os.environ.copy()
    env.setdefault("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    env.setdefault("OMPI_MCA_coll_ucc_enable", "0")
    proc = subprocess.run(cmd, env=env, check=False, timeout=PARETO_SWEEP_TIMEOUT_S)
    assert proc.returncode == 0, f"pareto_runner failed with exit code {proc.returncode}"
    assert out_json.exists(), f"Expected Pareto JSON output at {out_json}"

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    validate_pareto_payload(payload, spec, select_workloads(None, spec))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-repository contract with the real trtllm-ci static recipe parser."""

import os
import runpy
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only


def test_ci_discovers_faked_moe_descriptors(monkeypatch):
    harness = Path(__file__).resolve().parents[1]
    ci = Path(os.environ.get("TRTLLM_CI_ROOT", harness.parents[3] / "trtllm-ci"))
    sources = ci / "scripts/moduleperf/sync/sources.py"
    if not sources.is_file() and "TRTLLM_CI_ROOT" not in os.environ:
        pytest.skip("set TRTLLM_CI_ROOT to a trtllm-ci checkout to run this integration test")

    # sources.py adds its sibling CI helpers to sys.path; restore the path after the test.
    monkeypatch.syspath_prepend(str(sources.parent))
    parse = runpy.run_path(str(sources))["parse_subgraph_recipes"]
    expected = {
        "deepseek_v41_moe": ("deepseek_v41", "deepseek_v4_1_flash_nvfp4__sm_103__dep2"),
        "kimi_k31_moe": ("kimi_k31", "kimi_k31_pro_nvfp4__sm_107__tep8"),
        "kimi_k31_dep16_moe": ("kimi_k31", "kimi_k31_pro_nvfp4__sm_107__dep16"),
        "kimi_k31_dep16_gen_moe": ("kimi_k31", "kimi_k31_pro_nvfp4__sm_107__dep16"),
        "minimax_m3_1_flash_dep16_gen_moe": ("minimax_m3", "minimax_m3_1_flash_nvfp4__sm_107__dep"),
    }
    for name, (family, target) in expected.items():
        path = harness / "recipes/faked" / f"{name}.py"
        (recipe,) = parse(str(path), path.read_text())
        assert (recipe.name, recipe.module, recipe.family, recipe.impl) == (
            f"{name}_faked",
            "moe",
            family,
            "v2_faked",
        )
        assert recipe.resolved and recipe.checkpoints == (target,)

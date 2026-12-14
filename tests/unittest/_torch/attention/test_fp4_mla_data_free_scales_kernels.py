# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP4 MLA kernels under the data-free global scales (TRTLLM_FP4_MLA_DATA_FREE_SCALES=1).

The FP4 MLA package reads the switch once, at import, so every check here runs in a fresh
interpreter. The kernel tests of ``test_fp4_mla.py`` build their references from the package
global scales, so with the switch on they check the kernels against the data-free scale algebra:
Q and KV global scale 1, P global scale 1344. SM107 only, like the CuTe DSL kernels.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.attention_backend.fp4_mla import (
    FP4_MLA_DATA_FREE_SCALES_ENV,
    _cutedsl_backend_available,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or not _cutedsl_backend_available(),
    reason="requires Rubin SM107 and the CuTe DSL runtime",
)

_FP4_MLA_TESTS = Path(__file__).resolve().with_name("test_fp4_mla.py")
# The kernel tests of test_fp4_mla.py whose results depend on the global scales: the CuTe DSL
# decode (Q and P operands), the cache writes, the V repack and the context path. The Triton
# decode does not take the data-free scales (validate_fp4_mla_data_free_scales rejects it).
_SCALE_DEPENDENT_TESTS = (
    "(decode or generation_update or context_resumed_inside_tile or helix_scatter or v_repack)"
    " and not triton"
)
_SCALES_PROBE = """
import json

from tensorrt_llm._torch.attention_backend import fp4_mla
from tensorrt_llm._torch.attention_backend.fp4_mla import (
    fp4_mla_cutedsl_mufu16,
    fp4_mla_cutedsl_mufu16_fused_v_transpose,
)

print(json.dumps({
    "data_free": fp4_mla.FP4_MLA_DATA_FREE_SCALES,
    "q": fp4_mla.FP4_MLA_Q_GLOBAL_SCALE,
    "kv": fp4_mla.FP4_MLA_KV_GLOBAL_SCALE,
    "p": fp4_mla.FP4_MLA_P_GLOBAL_SCALE,
    "p_mufu16": fp4_mla_cutedsl_mufu16.FP4_MLA_P_GLOBAL_SCALE,
    "p_fused_v": fp4_mla_cutedsl_mufu16_fused_v_transpose.FP4_MLA_P_GLOBAL_SCALE,
}))
"""


def _run_python(args, switch, timeout):
    env = {key: value for key, value in os.environ.items() if key != FP4_MLA_DATA_FREE_SCALES_ENV}
    if switch is not None:
        env[FP4_MLA_DATA_FREE_SCALES_ENV] = switch
    return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, env=env, timeout=timeout
    )


@pytest.mark.parametrize("switch", [None, "0", "1"], ids=["unset", "off", "on"])
def test_switch_sets_the_package_and_kernel_global_scales(switch):
    result = _run_python(["-c", _SCALES_PROBE], switch, timeout=900)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    lines = [text for text in result.stdout.splitlines() if text.startswith("{")]
    assert lines, result.stdout[-3000:]
    scales = json.loads(lines[-1])
    if switch == "1":
        p_global_scale = 448.0 * 6.0 / 2.0
        expected = {"data_free": True, "q": 1.0, "kv": 1.0, "p": p_global_scale}
    else:
        p_global_scale = 448.0 * 6.0
        expected = {
            "data_free": False,
            "q": p_global_scale / 400.0,
            "kv": p_global_scale / 30.0,
            "p": p_global_scale,
        }
    expected.update(p_mufu16=p_global_scale, p_fused_v=p_global_scale)
    assert scales == expected


def test_fp4_mla_kernel_tests_pass_with_data_free_scales():
    args = ["-m", "pytest", "-q", "-p", "no:cacheprovider", str(_FP4_MLA_TESTS)]
    result = _run_python([*args, "-k", _SCALE_DEPENDENT_TESTS], "1", timeout=5400)
    output = result.stdout[-8000:] + result.stderr[-4000:]
    assert result.returncode == 0, output
    summary = result.stdout.strip().splitlines()[-1]
    # Every selected test must run: a skip would hide the mode under test.
    assert re.search(r"\b[1-9]\d* passed\b", summary) and "skipped" not in summary, output

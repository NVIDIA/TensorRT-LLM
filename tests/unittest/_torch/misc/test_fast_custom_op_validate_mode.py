# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run op tests with TLLM_VALIDATE_CUSTOM_OPS=1, which registers every fast_custom_op through
torch.library.custom_op, so an op that returns an undeclared alias of an input fails here."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

_UNITTEST_ROOT = Path(__file__).resolve().parents[2]

# Short tests that between them call each ported op family. Several need SM 10.0 kernels
# (trtllm-gen MoE), so the set runs only there.
_OP_TESTS = (
    "_torch/attention/test_mla_locality_domain.py",
    "_torch/compilation/test_add_norm.py",
    "_torch/kernels/parallel/test_dense_gemm_act_fusion.py",
    "_torch/kernels/parallel/test_finegrained_mixed_dtype_gemm.py",
    "_torch/kernels/parallel/test_w4a8_mxfp4_mxfp8_gemm.py",
    "_torch/kernels/parallel/test_weight_only_quant_gemm.py",
    "_torch/modeling_v2/models/kimi_k3_vl/ops/moe/test_modeling_v2_k3_moe.py",
    "_torch/modeling_v2/models/kimi_k3_vl/ops/norm/test_modeling_v2_rms_norm_gated_token_major.py",
    "_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_fp8_block_scale_moe_runner.py",
    "_torch/modeling_v2/norm/test_modeling_v2_flashinfer_fused_add_rmsnorm.py",
    "_torch/modules/test_qwen4_exp_hyper_connection.py",
    "_torch/moe/models/kimi_k3/general/test_situ_and_mul.py",
    "_torch/moe/kernels/serial/decode/test_moe_lowm_fc2.py",
    "_torch/peft/test_moe_lora_op.py",
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 100, reason="needs an SM 10.0 GPU"
)
def test_op_tests_pass_with_validated_custom_ops() -> None:
    # The per-test timeout makes a hung op test fail under its own id instead of the whole run.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-q",
            "-rfE",
            "--timeout=300",
            *_OP_TESTS,
        ],
        cwd=_UNITTEST_ROOT,
        env=dict(os.environ, TLLM_VALIDATE_CUSTOM_OPS="1"),
        capture_output=True,
        text=True,
        timeout=1800,
    )
    failed = [line for line in result.stdout.splitlines() if line.startswith(("FAILED ", "ERROR "))]
    assert result.returncode == 0, "\n".join(
        [*failed, "", result.stdout[-20000:], result.stderr[-5000:]]
    )

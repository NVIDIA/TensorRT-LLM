# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for TMEM accumulator handoffs in GLM-5.2 TEP4 kernels."""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_KERNELS = (
    Path(__file__).resolve().parents[8]
    / "tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels"
)


def _calls(kernel: str) -> list[ast.Call]:
    tree = ast.parse((_KERNELS / f"{kernel}.py").read_text())
    return sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call)), key=lambda n: n.lineno)


@pytest.mark.parametrize(
    "kernel, acquires, loads, releases",
    [
        ("moe/moe_prefill_router_partials", 2, 1, 1),
        ("moe/moe_decode_router_partials", 1, 1, 1),
        ("gemm/moe_prefill_shared", 2, 1, 1),
        ("gemm/moe_prefill_shared_splitk", 1, 1, 1),
        ("gemm/_projection_tcgen05_template", 1, 1, 1),
        ("gemm/_projection_tcgen05_mxf8_template", 1, 1, 2),
        ("gemm/self_attn_indexer_pre_indexer_proj_m64_n160_k6144_tf32", 1, 2, 1),
    ],
)
def test_glm_accumulator_handoffs(kernel: str, acquires: int, loads: int, releases: int) -> None:
    """Check each direct load and drain, including both MXF8 epilogue branches."""
    events = []
    for call in _calls(kernel):
        name = ast.unparse(call.func)
        if name == "prims.tcgen05_fence":
            events.append(ast.unparse(call.args[0]).split(".")[-1])
        elif name == "prims.tcgen05_ld":
            events.append("tcgen05_ld")
        elif name == "prims.tcgen05_wait":
            assert ast.unparse(call.args[0]) == "prims.Tcgen05Wait.LOAD"
            events.append("tcgen05_wait")
    assert (
        events
        == ["AFTER_THREAD_SYNC"] * acquires
        + (["tcgen05_ld", "tcgen05_wait"] * loads + ["BEFORE_THREAD_SYNC"]) * releases
    )


@pytest.mark.parametrize(
    "kernel", ["mlp_prefill_dense_up_swiglu_mxf8", "dense_blockscaled_gemm_persistent"]
)
def test_glm_accumulator_pipeline(kernel: str) -> None:
    """Both early and regular releases must drain the consuming thread's loads."""
    names = [ast.unparse(call.func) for call in _calls(f"gemm/{kernel}")]
    assert "make_accumulator_pipeline" in names
    assert names.count("release_accumulator") == 2
    assert "acc_pipeline.consumer_release" not in names

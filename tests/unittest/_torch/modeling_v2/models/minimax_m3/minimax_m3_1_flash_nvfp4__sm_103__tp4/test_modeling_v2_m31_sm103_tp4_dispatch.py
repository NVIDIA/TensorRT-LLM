# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 tp4 ModelCore's decode dispatch table (``modeling.py``, imported here as ``dispatch``): its row ranges
against the catalog cells that certify them and the kernels' own limits, the selection for every decode row count,
and the miss / uncovered policy.

CPU only: nothing here launches a kernel.
"""

import pytest

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4 import (  # noqa: E501
    modeling as dispatch,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops import (  # noqa: E501
    m3_mc_allreduce,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops import (  # noqa: E501
    mxfp8_low_m_gemm as low_m,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops.gemm.m3_mx_gemv import (  # noqa: E501
    DENSE_DOWN,
    DENSE_GATE_UP,
    O_PROJ,
    QKV,
    QKV_SPARSE,
    SHARED_DOWN,
    SHARED_GATE_UP,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops.m3_moe import (  # noqa: E501
    op as moe_op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops.mx_gemv import (  # noqa: E501
    op as mx_gemv,
)

pytestmark = pytest.mark.cpu_only

PROJECTIONS = (QKV_SPARSE, QKV, O_PROJ, SHARED_GATE_UP, SHARED_DOWN, DENSE_GATE_UP, DENSE_DOWN)
ROWS = range(1, dispatch.DECODE_MAX_TOKENS + 2)  # every decode row count and the first one past it


@pytest.fixture(autouse=True)
def _policy():
    """Every test starts outside require mode with nothing logged, and leaves it so."""
    dispatch.set_require(False)
    dispatch.reset_logged()
    yield
    dispatch.set_require(False)
    dispatch.reset_logged()


@pytest.mark.parametrize("fast_path", dispatch.FAST_PATHS, ids=lambda r: r.path)
def test_every_covered_shape_is_a_certified_cell(fast_path) -> None:
    uncertified = fast_path.keys - fast_path.certified()
    assert not uncertified, (
        f"{fast_path.path} covers {sorted(uncertified, key=str)} but "
        f"{type(fast_path.entry).__name__}.CELLS certifies none of them: add a cell or narrow the range"
    )


def test_the_fast_path_names_are_unique() -> None:
    names = [r.path for r in dispatch.FAST_PATHS]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("nk", PROJECTIONS, ids=str)
def test_gemv_rows_are_the_rows_the_kernel_serves(nk) -> None:
    n, k = nk
    served = {m for m in range(1, mx_gemv.MAX_TOKENS + 1) if mx_gemv.serves(n, k, m, False)}
    assert dispatch.MX_GEMV_ROWS[nk] == served
    served_bf16 = [m for m in range(1, mx_gemv.MAX_TOKENS + 1) if mx_gemv.serves(n, k, m, True)]
    assert served_bf16 == list(range(1, dispatch.MX_GEMV_BF16_MAX_TOKENS[nk] + 1))


@pytest.mark.parametrize("nk", sorted(dispatch.LOW_M_GEMM_MAX_TOKENS), ids=str)
def test_low_m_gemm_rows_are_its_configuration_limit(nk) -> None:
    warps, cluster_k, max_m, row_tiles = low_m.get_config(*nk)
    assert dispatch.LOW_M_GEMM_MAX_TOKENS[nk] == max_m
    for m in range(1, max_m + 1):
        assert low_m._smem_bytes(m, nk[1], warps, cluster_k, row_tiles) <= low_m._MAX_DYNAMIC_SMEM


def test_the_plans_are_the_all_reduce_buckets() -> None:
    """The first two plans are the 8- and 16-row buckets the decode worker's steps take (one or two requests with 7
    draft tokens); the last plan reaches the prebuilt rows."""
    assert tuple(p.max_tokens for p in dispatch.DECODE_PLANS[:2]) == m3_mc_allreduce.BUCKETS[:2]
    assert dispatch.DECODE_PLANS[-1].max_tokens == dispatch.DECODE_MAX_TOKENS
    assert (
        dispatch.FUSED_DECODE_MAX_TOKENS <= m3_mc_allreduce.max_rows() <= dispatch.DECODE_MAX_TOKENS
    )


def test_the_8_row_moe_state_takes_its_kernel() -> None:
    """Only the 8-row, shared-expert, fused-router state builds from the 8-token kernel."""
    assert moe_op.ENGINE8_TOKENS == frozenset({8})
    assert moe_op._engine8_config(None, 128, 7, True, {"fused_router": 1}) is None
    assert moe_op._engine8_config(None, 128, 8, False, {"fused_router": 1}) is None
    assert moe_op._engine8_config(None, 128, 8, True, {}) is None


def _expected_moe(rows: int):
    if rows <= dispatch.MOE_ENGINE_MAX_TOKENS:
        return "m3_moe_engine"
    if rows <= m3_mc_allreduce.max_rows():
        return "mc_finalize_allreduce_norm"
    return None


def _expected_router(rows: int):
    if rows == 1:
        return "m3_router_gemv"
    if rows <= dispatch.ROUTER_TC_MAX_TOKENS:
        return "m3_router_tc"
    return None


@pytest.mark.parametrize("rows", ROWS)
def test_selection(rows) -> None:
    assert dispatch.is_decode_step(rows) == (rows <= dispatch.FUSED_DECODE_MAX_TOKENS)
    if rows <= dispatch.DECODE_MAX_TOKENS:
        assert dispatch.plan_for(rows).name == (
            "tiny" if rows <= 8 else "small" if rows <= 16 else "verify"
        )
    else:
        with pytest.raises(AssertionError, match="no decode plan"):
            dispatch.plan_for(rows)
    assert dispatch.moe_path(rows) == _expected_moe(rows)
    assert dispatch.router_path(rows) == _expected_router(rows)


@pytest.mark.parametrize("rows", (8, 16))
def test_the_decode_worker_steps_take_the_decode_kernels(rows) -> None:
    """One or two requests verifying 7 draft tokens: the decode-kernel layer with the multicast boundaries and the
    o_proj push; the 8-row step takes the MoE engine with its push, the 16-row step the unfinalized MoE with the
    finalize all-reduce."""
    assert dispatch.is_decode_step(rows)
    plan = dispatch.plan_for(rows)
    assert plan.attn_mc_ar and plan.moe_mc_ar and plan.qkv_prequant
    assert dispatch.ATTN_PUSH.covers(rows)
    assert dispatch.MC_ALLREDUCE.covers(rows)
    if rows == 8:
        assert dispatch.moe_path(rows) == dispatch.MOE_ENGINE.path
        assert dispatch.MOE_PUSH.covers(rows)
    else:
        assert dispatch.moe_path(rows) == dispatch.MC_FINALIZE.path
    assert rows <= dispatch.NVFP4_SELECT_EARLY_MAX_ROWS


def test_a_miss_raises_only_under_require() -> None:
    dispatch.missed("m3_moe_engine", 8, "test")
    dispatch.set_require(True)
    with pytest.raises(dispatch.FastPathUnavailable, match="m3_moe_engine"):
        dispatch.missed("m3_moe_engine", 8, "test")

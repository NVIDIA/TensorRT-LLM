# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tp4 (Rubin) decode target's fast-path table (``modeling.py``: the row ranges and the selection functions), only
where a wrong entry would compute a wrong result or fault: every covered shape is a certified catalog cell, the paths
with no SM 10.7 build (or not yet driven on SM 10.7) cover nothing, every decode boundary and push takes the multicast
all-reduce, the full-context plans run at the geometry and capacity their cells certify, and the generation router takes
the cluster kernel only on its rows and on a device that co-schedules it.

CPU only: nothing here launches a kernel.
"""

import pytest

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4 import (  # noqa: E501
    modeling as dispatch,
)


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


# ------------------------------------------------------------------ the paths still off on SM 10.7

OFF_ON_SM107 = (
    dispatch.DENSE_DECODE_SPLIT,
    dispatch.LONG_SELECT,
    dispatch.MC_FINALIZE,
)


@pytest.mark.parametrize("fast_path", OFF_ON_SM107, ids=lambda r: r.path)
def test_paths_without_an_sm107_build_cover_nothing(fast_path) -> None:
    assert not fast_path.keys, f"{fast_path.path} covers {sorted(fast_path.keys, key=str)}"


def test_decode_boundaries_take_the_multicast_all_reduce() -> None:
    """Every decode boundary (and the o_proj / dense-down / MoE pushes into it) runs on the SM 10.7 TP4 multicast
    all-reduce; the generic layer keeps the built-in all-reduce."""
    assert dispatch.MC_ALLREDUCE.keys == frozenset(range(1, dispatch.DECODE_MAX_TOKENS + 1))
    assert dispatch.DRAFT_MC_AR.keys == frozenset(range(1, 9))
    assert dispatch.ATTN_PUSH_MAX_TOKENS == 8
    assert dispatch.DENSE_PUSH_MAX_TOKENS == 8
    assert dispatch.MOE_PUSH_MAX_TOKENS == dispatch.MOE_ENGINE_MAX_TOKENS
    assert dispatch.GENERIC_MC_AR_MAX_TOKENS == 0
    assert dispatch.GENERIC_MC_AR_FOLDED_MAX_TOKENS == 0


# ------------------------------------------------------------------ the dense layers' full-context decode


def test_the_fullctx_plans_run_what_the_cells_certify() -> None:
    """The forward's prebuilt plans use the op's TP4 geometry (16 query heads, 1 KV head of 128 per rank), the K/V
    capacity its cells run at, and splits inside the standalone reducer's range (``is_valid`` checks none of these)."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops import (  # noqa: E501
        m3_fullctx_decode as kernel,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention import (  # noqa: E501
        m3_fullctx_decode as entry,
    )

    assert (kernel.HEADS, kernel.KV_HEADS, kernel.HEAD_DIM) == (16, 1, 128)
    assert kernel.HEADS_PER_KV == 16
    assert entry.MAX_KV_LEN == dispatch.FULLCTX_DECODE_MAX_KV_LEN
    for recipe in dispatch.FULLCTX_DECODE_RECIPES.values():
        assert 2 <= recipe["splits"] <= 128  # the standalone reducer's range


# ------------------------------------------------------------------ the generation router


@pytest.mark.parametrize("rows", [1, 8, 9, 13, 14, 16, 17, 48])
@pytest.mark.parametrize("cluster16", [True, False])
def test_the_generation_router_takes_router_tc_only_on_its_rows(
    monkeypatch, rows, cluster16
) -> None:
    """The built-in gate's choice (``ops/moe/m3_router_logits``): router_tc on 9..16 bf16 rows when the device
    co-schedules 16-CTA clusters; the fp32 router otherwise. Context steps never take it (the prefill target routes on
    ``m3_fp32_linear``)."""
    import torch

    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe import (  # noqa: E501
        m3_router_logits as router,
    )

    calls = []
    monkeypatch.setattr(router, "m3_router_tc", lambda *a: calls.append("tc") or [a[0]])
    monkeypatch.setattr(router, "m3_fp32_linear", lambda *a: calls.append("fp32") or a[0])
    h = torch.zeros(rows, 64, dtype=torch.bfloat16)
    router.m3_router_logits(h, torch.zeros(128, 64), False, cluster16)
    assert calls == ["tc" if cluster16 and 9 <= rows <= 16 else "fp32"]

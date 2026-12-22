# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the expert-path FC1 and FC2 + finalize on their cells, with one rank's 56 random MXFP4 experts packed
into the TRTLLM-Gen layout from their checkpoint form. The references are built here from the dequantized
checkpoint-layout weights (the ops' ``reference`` says so): FC1 against FP32 SiTU-GLU of the gathered rows, FC2 +
finalize against the FP32 down projection and the k-order weighted sum, on a sample of rows. The Lamport builds
(fc1_fc2 edge) must give the plain builds' bits."""

import zlib

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.kernels.moe.plan import (  # noqa: E501, E402
    RoutingPlan,
    bucket_rows,
    tile_n_for,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe.k3_fc1 import (  # noqa: E501, E402
    LOCAL_EXPERTS,
    k3_moe_fc1,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe.k3_fc2_finalize import (  # noqa: E501, E402
    k3_moe_fc2_finalize,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe.k3_routing_plan import (  # noqa: E501, E402
    k3_moe_routing_plan,
)

__extra_import_path__ = ["../../../..", "."]
from _moe_inputs import (  # noqa: E402
    HIDDEN,
    INTER,
    NUM_EXPERTS,
    SF_VEC,
    TOP_K,
    Experts,
    assert_mxfp8_close,
    dequant_mxfp8,
    generator,
    mxfp8_rows,
    random_routing,
    situ_glu,
    sm107,
)
from _validating import assert_within_ulp, validating  # noqa: E402

pytestmark = sm107()

#: The rank's experts: EP rank 5 of 16.
SLOT_START = 5 * LOCAL_EXPERTS
#: Received rows of the largest cell (16 ranks x 128 tokens), the workspaces' capacity.
MAX_ROWS = 16 * 128
#: Rows of each reference sample.
SAMPLE = 192


@pytest.fixture(scope="module")
def experts() -> Experts:
    return Experts(LOCAL_EXPERTS, SLOT_START, seed=1234)


def _plan(ids: torch.Tensor) -> RoutingPlan:
    rows = ids.shape[0]
    plan = RoutingPlan.empty(
        torch.device("cuda"),
        bucket_rows(rows, NUM_EXPERTS, MAX_ROWS),
        LOCAL_EXPERTS,
        tile_n_for(rows, NUM_EXPERTS),
    )
    k3_moe_routing_plan(ids, SLOT_START, LOCAL_EXPERTS, plan)
    return plan


def _valid_rows(plan: RoutingPlan):
    """``(permuted rows, their local expert)`` of every pair the plan placed."""
    p2e = plan.permuted_idx_to_expanded_idx[: int(plan.total_num_padded_tokens)]
    rows = torch.nonzero(p2e >= 0).flatten()
    expert = torch.searchsorted(plan.expert_offsets, rows, right=True) - 1
    return rows, expert


def _canonical(q: torch.Tensor) -> torch.Tensor:
    b = q.view(torch.uint8)
    return torch.where(b == 0x80, torch.zeros_like(b), b)


@pytest.mark.parametrize("cell", k3_moe_fc1.CELLS, ids=[c.why[:40] for c in k3_moe_fc1.CELLS])
def test_fc1_cells(cell, experts) -> None:
    rows, lamport = cell.spec["rows"], cell.spec["lamport"]
    gen = generator(zlib.crc32(cell.why.encode()))
    x, x_sf = mxfp8_rows(rows, gen)
    ids, _ = random_routing(rows, gen)
    plan = _plan(ids)
    p = plan.permuted_idx_to_expanded_idx.shape[0]
    act = torch.empty(p, INTER, dtype=torch.float8_e4m3fn, device="cuda")
    act_sf = torch.empty(p, INTER // SF_VEC, dtype=torch.uint8, device="cuda")
    with validating(k3_moe_fc1):
        k3_moe_fc1(x, x_sf, experts.weights, plan, act, act_sf)
    valid, expert = _valid_rows(plan)
    assert valid.numel() > 0

    pick = torch.randperm(valid.numel(), generator=gen, device="cuda")[:SAMPLE]
    pv, pe = valid[pick], expert[pick]
    src = plan.permuted_idx_to_expanded_idx[pv].long() // TOP_K
    xd = dequant_mxfp8(x[src], x_sf[src])
    ref = torch.empty(pv.numel(), INTER, device="cuda")
    with true_fp32_matmul():
        for e in pe.unique().tolist():
            sel = pe == e
            g = xd[sel] @ experts.dense(e, "w1").t()
            u = xd[sel] @ experts.dense(e, "w3").t()
            ref[sel] = situ_glu(g, u)
    assert_mxfp8_close(act[pv], act_sf[pv], ref, "FC1")

    if lamport:
        slot = torch.full((p, INTER), 0x80, dtype=torch.uint8, device="cuda").view(
            torch.float8_e4m3fn
        )
        slot_sf = torch.full((p, INTER // SF_VEC), 0xFF, dtype=torch.uint8, device="cuda")
        prev = torch.zeros(p, INTER, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        prev_sf = torch.zeros(p, INTER // SF_VEC, dtype=torch.uint8, device="cuda")
        prev_rows = torch.tensor([p // 2], dtype=torch.int32, device="cuda")
        with validating(k3_moe_fc1):
            k3_moe_fc1(
                x, x_sf, experts.weights, plan, slot, slot_sf, True, (prev, prev_sf, prev_rows)
            )
        assert torch.equal(_canonical(slot[valid]), _canonical(act[valid])), (
            "Lamport FC1 act differs"
        )
        assert torch.equal(slot_sf[valid], act_sf[valid]), "Lamport FC1 act_sf differs"
        assert not bool((slot.view(torch.uint8)[valid] == 0x80).any()), "FC1 wrote the act sentinel"
        half = p // 2
        assert bool((prev.view(torch.uint8)[:half] == 0x80).all()), (
            "the previous act slot is not re-armed"
        )
        assert bool((prev_sf[:half] == 0xFF).all()), "the previous act_sf slot is not re-armed"


@pytest.mark.parametrize(
    "cell", k3_moe_fc2_finalize.CELLS, ids=[c.why[:40] for c in k3_moe_fc2_finalize.CELLS]
)
def test_fc2_finalize_cells(cell, experts) -> None:
    rows, lamport = cell.spec["rows"], cell.spec["lamport"]
    gen = generator(zlib.crc32(cell.why.encode()))
    ids, topk_w = random_routing(rows, gen)
    plan = _plan(ids)
    p = plan.permuted_idx_to_expanded_idx.shape[0]
    act, act_sf = mxfp8_rows(p, gen, cols=INTER)
    out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    y = torch.empty(p, HIDDEN, dtype=torch.bfloat16, device="cuda")
    with validating(k3_moe_fc2_finalize):
        k3_moe_fc2_finalize(act, act_sf, experts.weights, plan, topk_w, out, y)

    e2p = plan.expanded_idx_to_permuted_idx[: rows * TOP_K].view(rows, TOP_K).long()
    sample = torch.randperm(rows, generator=gen, device="cuda")[: min(rows, 64)]
    valid_rows, expert = _valid_rows(plan)
    expert_of = torch.full((p,), -1, dtype=torch.long, device="cuda")
    expert_of[valid_rows] = expert
    ref = torch.zeros(sample.numel(), HIDDEN, device="cuda")
    actd = dequant_mxfp8(act, act_sf)
    with true_fp32_matmul():
        for i, r in enumerate(sample.tolist()):
            for k in range(TOP_K):
                pr = int(e2p[r, k])
                if pr < 0:
                    continue
                y_ref = (actd[pr] @ experts.dense(int(expert_of[pr]), "w2").t()).to(torch.bfloat16)
                ref[i] += topk_w[r, k].float() * y_ref.float()
    ref = ref.to(torch.bfloat16)
    # FC2 sums K = 3072 in its own order before the BF16 rounding of each pair's row, then the finalize adds up to 16
    # rounded rows in FP32: a few BF16 steps of the row scale per element, under one in aggregate.
    assert_within_ulp(out[sample], ref, element_ulp=8.0, rms_ulp=1.0)
    no_pair = (e2p < 0).all(1)
    assert bool((out[no_pair] == 0).all()), "a row without a local pair is not zero"

    if lamport:
        out2 = torch.empty_like(out)
        rows_used = torch.zeros(1, dtype=torch.int32, device="cuda")
        with validating(k3_moe_fc2_finalize):
            k3_moe_fc2_finalize(act, act_sf, experts.weights, plan, topk_w, out2, y, rows_used)
        assert torch.equal(out2.view(torch.int16), out.view(torch.int16)), (
            "Lamport FC2 differs from plain"
        )
        assert int(rows_used) == int(plan.total_num_padded_tokens), "FC2 stored another rows word"

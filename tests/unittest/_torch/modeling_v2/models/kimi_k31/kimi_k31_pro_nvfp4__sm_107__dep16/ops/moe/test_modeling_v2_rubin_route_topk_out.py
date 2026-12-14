# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rubin_route_topk_out entry: a sample of its cells writes noaux_tc_op's bits into the caller's rows on
SM107, and nothing past them."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16.ops.moe.rubin_route_topk_out import (  # noqa: E501
    rubin_route_topk_out,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe._rubin_moe_common import TOP_K

__extra_import_path__ = ["../../../../..", "../../../kernels/moe", "../../.."]
from _k31_utils import cpu_or_sm, on_sm, sample_cells
from _rubin_route_tail_inputs import request_logits  # noqa: E402 — needs the path declared above
from _validating import certifying  # noqa: E402,F401 -- path above; fixture by name

pytestmark = cpu_or_sm(107)
gpu = on_sm(107)

STALE_ID = -7


def _outputs(out_rows, device):
    return (
        torch.full((out_rows, TOP_K), STALE_ID, dtype=torch.int32, device=device),
        torch.full((out_rows, TOP_K), float("nan"), device=device),
    )


def _check_today(m, logits, bias, scale, ids, weights):
    """noaux_tc_op's bits in rows [0, m), the stale values past them."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers noaux_tc_op

    want_w, want_ids = torch.ops.trtllm.noaux_tc_op(logits, bias, 1, 1, TOP_K, scale)
    assert torch.equal(ids[:m], want_ids.to(torch.int32)), "experts differ from noaux_tc_op"
    assert torch.equal(weights[:m].view(torch.int32), want_w.float().view(torch.int32)), (
        "weights differ from noaux_tc_op"
    )
    assert bool((ids[m:] == STALE_ID).all()) and bool(weights[m:].isnan().all()), (
        "rows past the logits were written"
    )


CELLS = sample_cells(rubin_route_topk_out.CELLS, size_key="rows")[:2]


@gpu
@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:48] for c in CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811 -- fixture resolved by name
    certifying(rubin_route_topk_out)
    spec = cell.spec
    m, scale = spec["rows"], spec.get("scale", 1.0)
    logits, bias = request_logits(
        m, zlib.crc32(cell.why.encode()), spec.get("mode", "realistic"), "cuda"
    )
    ids, weights = _outputs(spec["out_rows"], "cuda")
    rubin_route_topk_out(logits, bias, scale, ids, weights)
    torch.cuda.synchronize()
    _check_today(m, logits, bias, scale, ids, weights)
    ref_ids, ref_weights = rubin_route_topk_out.reference(logits, bias, scale, ids, weights)
    assert torch.equal(ids[:m], ref_ids), "selected experts differ from the reference"
    # The reference's FP32 sum of the 16 picks may take another order: two ulp at most.
    torch.testing.assert_close(weights[:m], ref_weights, rtol=2**-22, atol=0)


# ---- the slot map (adaptive EPLB): the routing launch writes the dispatch router's slots and counts ------------------


def _router_reference():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[6] / "moe" / "adaptive_eplb_router_reference.py"
    spec = importlib.util.spec_from_file_location("adaptive_eplb_router_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _route_table(seed):
    """A planned layout of 896 experts on 960 slots (EP16, 32 replicas) with random shares, packed."""
    import numpy as np

    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import policy

    rng = np.random.default_rng(seed)
    geo = policy.ExpertGeometry(num_experts=896, num_slots=960, ep_size=16)
    homes = geo.home_layout().tolist()
    home_slot = [s[0] for s in policy._expert_slots_of(homes, 896)]
    load = rng.pareto(1.2, 896) * 50
    slots_of = policy._place_replicas(
        load.tolist(), homes, home_slot, geo, policy.active_slots(geo)
    )
    layout = [-1] * 960
    for expert, slots in enumerate(slots_of):
        for slot in slots:
            layout[slot] = expert
    shares = [float(rng.random()) if e >= 0 else 0.0 for e in layout]
    return policy.build_route_tables(layout, shares, 896, 960).packed()


@gpu
@pytest.mark.parametrize(
    "m, real, requests, recording, first, rank",
    [
        (510, 102, 102, 1, True, 3),
        (300, 4, 6, 1, False, 0),
        (384, 384, 384, 0, True, 15),
        (257, 0, 0, 1, True, 7),
    ],
    ids=["b102", "padding-requests", "not-recording", "no-requests"],
)
def test_a_slot_map_writes_the_dispatch_routers_slots_and_counts_its_picks(
    m, real, requests, recording, first, rank
):
    """The slot-mapping launch (``slot_map``) against the same logits' expert ids mapped by the dispatch router's
    reference (``adaptive_eplb_router_reference.slots_of``, token row = row, this rank), the weights unchanged, the
    live rows' picks counted under the recording flag and the forward added on the first call."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16.adaptive_eplb import (
        RouteSlotMap,
    )

    ref = _router_reference()
    gen = torch.Generator(device="cuda").manual_seed(m)
    logits = torch.randn(m, 896, device="cuda", generator=gen) * 2
    bias = torch.zeros(896, device="cuda")
    ids, weights = _outputs(m, "cuda")
    rubin_route_topk_out(logits, bias, 2.5, ids, weights)
    packed = _route_table(m)
    stats = torch.zeros(896, dtype=torch.float32, device="cuda")
    forwards = torch.zeros(1, dtype=torch.int64, device="cuda")
    enabled = torch.tensor([recording], dtype=torch.int32, device="cuda")
    word = torch.tensor([(requests << 16) | real], dtype=torch.int32, device="cuda")
    tables = torch.tensor(packed, dtype=torch.int32, device="cuda")
    slots, slot_weights = _outputs(m, "cuda")
    slot_map = RouteSlotMap(tables, stats, forwards, enabled, word, m, first, rank, 960)
    rubin_route_topk_out(logits, bias, 2.5, slots, slot_weights, slot_map=slot_map)
    torch.cuda.synchronize()
    assert slots.tolist() == ref.slots_of(ids.tolist(), rank, packed, 896, 960)
    assert torch.equal(slot_weights.view(torch.int32), weights.view(torch.int32))
    counted = m
    if requests == 0:
        counted = 0
    elif real < requests and m % requests == 0:
        counted = m // requests * real
    if not recording:
        counted = 0
    want = torch.bincount(ids[:counted].reshape(-1).long(), minlength=896).float()
    assert torch.equal(stats, want)
    assert int(forwards.item()) == (1 if recording and first else 0)


def test_a_slot_map_needs_the_multi_cta_launch():
    if not torch.cuda.is_available():
        pytest.skip("needs a device for the operands")
    logits = torch.zeros(256, 896, device="cuda")
    ids, weights = _outputs(256, "cuda")
    with pytest.raises(ValueError, match="more than 256 rows"):
        rubin_route_topk_out(
            logits, torch.zeros(896, device="cuda"), 1.0, ids, weights, slot_map=object()
        )

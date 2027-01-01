# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the MegaMoE routing side the targets run ahead of the kernel.

* `megamoe_expert_slots`: placements (the engine's default, and the checks that refuse an invalid one), and the slot
  tables the routing launch reads (looked up with `_megamoe_reference.megamoe_slots`, the launch's id -> slot
  arithmetic in plain torch), bit for bit the engine's replica table and hash, and followed by a captured lookup when
  an expert move rewrites the table in place.
* `megamoe_stage_inputs`: the routed rows staged into a bucket, idle rows past the live ones.
* `megamoe_workspace` (`megamoe_token_buckets`) and its helpers: the bucket ladder (the engine's), the bucket pick and
  the shared-workspace probe. The symmetric rendezvous itself needs 4 ranks and is exercised by
  `test_modeling_v2_cute_dsl_megamoe_nvfp4.py`.
"""

import pytest
import torch

__extra_import_path__ = [
    "../../../..",
    "../..",
]  # _validating; the family test directory (_megamoe_reference)
from _megamoe_reference import megamoe_slots, megamoe_slots_by_placement  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_expert_slots import (  # noqa: E402
    megamoe_check_placement,
    megamoe_default_placement,
    megamoe_slot_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_stage_inputs import (  # noqa: E402
    megamoe_stage_inputs,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_workspace import (  # noqa: E402
    megamoe_pick_bucket,
    megamoe_shared_workspace_bytes,
    megamoe_token_buckets,
    megamoe_topk_idx_buffer,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
DEV = "cuda"
TOP_K, HIDDEN = 6, 5120


@pytest.mark.parametrize(
    "experts,slots,ep,rows",
    [(384, 384, 8, 1280), (384, 416, 32, 150), (128, 136, 4, 64)],
    ids=["dep8-one-copy", "dep32-copies", "ep4-copies"],
)
def test_slot_table_routes_as_the_placement(experts, slots, ep, rows):
    """The table looked up on the device gives the slots the placement itself names (copy `h(r) % copies`, rotated by
    the rank), at the deployed geometries and the EP4 test one."""
    ep_rank = 1  # copies are rotated by the rank, so a nonzero rank is the interesting one
    assignments = megamoe_default_placement(experts, slots, ep)
    table = megamoe_slot_table(assignments, experts, ep_rank, DEV)
    gen = torch.Generator(device=DEV).manual_seed(rows)
    ids = torch.randint(0, experts, (rows, 6), device=DEV, generator=gen, dtype=torch.int32)
    got = megamoe_slots(table, ids, experts)
    assert got.dtype == torch.int32
    assert torch.equal(got, megamoe_slots_by_placement(assignments, ids, ep_rank))


def _engine_default(num_experts: int, num_slots: int, ep: int):
    """The engine's initial assignment when no placement is configured (`_init_load_balancer`)."""
    local = num_slots // ep
    return [(r * num_experts // ep + j) % num_experts for r in range(ep) for j in range(local)]


@pytest.mark.parametrize("experts,slots,ep", [(384, 416, 32), (384, 384, 8), (128, 136, 4)])
def test_default_placement_is_the_engines_and_valid(experts, slots, ep):
    a = megamoe_default_placement(experts, slots, ep)
    assert a == _engine_default(experts, slots, ep)
    megamoe_check_placement(a, experts, ep)
    # every expert held, copies only from the extra slots
    counts = torch.bincount(torch.tensor(a), minlength=experts)
    assert counts.min() >= 1 and counts.sum() == slots


def test_invalid_placements_are_refused():
    with pytest.raises(ValueError):
        megamoe_default_placement(384, 400, 32)  # 400 % 32 != 0
    with pytest.raises(ValueError):
        megamoe_default_placement(384, 352, 32)  # fewer slots than experts
    good = megamoe_default_placement(128, 136, 4)
    bad = list(good)
    bad[1] = bad[0]  # rank 0 holds an expert twice
    with pytest.raises(ValueError):
        megamoe_check_placement(bad, 128, 4)
    missing = [e if e != 5 else 6 for e in good]
    with pytest.raises(ValueError):
        megamoe_check_placement(missing, 128, 4)


@pytest.mark.parametrize("ep_rank", [0, 3])
def test_replica_table_and_hash_match_the_engines_routing_launch(ep_rank):
    from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import (
        _replica_slots,
        replica_slot_table,
    )

    a = megamoe_default_placement(128, 136, 4)
    mine = megamoe_slot_table(a, 128, ep_rank, DEV)
    theirs = replica_slot_table(a, 128, ep_rank).to(DEV)
    assert torch.equal(mine, theirs)
    ids = torch.randint(0, 128, (300, 6), device=DEV, dtype=torch.int32)
    assert torch.equal(megamoe_slots(mine, ids, 128), _replica_slots(theirs, ids, 128))


def test_a_captured_lookup_follows_the_in_place_table_rewrite():
    a = megamoe_default_placement(128, 136, 4)
    table = megamoe_slot_table(a, 128, 1, DEV)
    ids = torch.randint(0, 128, (64, 6), device=DEV, dtype=torch.int32)
    out = torch.empty_like(ids)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out.copy_(megamoe_slots(table, ids, 128))
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(megamoe_slots(table, ids, 128))
    graph.replay()
    assert torch.equal(torch.tensor(a, device=DEV)[out.long()], ids.long())
    # move experts: rotate rank 0's and rank 1's windows' contents, rewrite the table in place
    moved = list(a)
    moved[0:34], moved[34:68] = a[34:68], a[0:34]
    megamoe_check_placement(moved, 128, 4)
    table.copy_(megamoe_slot_table(moved, 128, 1, DEV))
    graph.replay()
    assert torch.equal(torch.tensor(moved, device=DEV)[out.long()], ids.long())


@pytest.mark.parametrize(
    "cell", megamoe_stage_inputs.CELLS, ids=[c.why[:44] for c in megamoe_stage_inputs.CELLS]
)
def test_stage_inputs_cells(cell, certifying):  # noqa: F811
    certifying(megamoe_stage_inputs)
    n, max_t = cell.spec["rows"], cell.spec["max_t"]
    g = torch.Generator(device=DEV).manual_seed(n + max_t)
    slots = torch.randint(0, 400, (n, TOP_K), device=DEV, generator=g, dtype=torch.int32)
    weights = torch.rand(n, TOP_K, device=DEV, generator=g)
    x = torch.randint(0, 256, (n, HIDDEN // 2), device=DEV, generator=g, dtype=torch.uint8)
    xsf = torch.randint(0, 256, (n, HIDDEN // 16), device=DEV, generator=g, dtype=torch.uint8)
    idx = megamoe_topk_idx_buffer(max_t, TOP_K, DEV).fill_(12345)
    w = torch.full((max_t, TOP_K), 9.0, dtype=torch.float32, device=DEV)
    act = torch.full((max_t, HIDDEN // 2), 0x77, dtype=torch.uint8, device=DEV)
    sf = torch.full((max_t, HIDDEN // 16), 0x66, dtype=torch.uint8, device=DEV)
    megamoe_stage_inputs(slots, weights, idx, w, x, xsf, act, sf)
    expected_dtype = torch.int32 if torch.cuda.get_device_capability() == (10, 7) else torch.int64
    ref_idx, ref_w = megamoe_stage_inputs.reference(slots, weights, max_t, expected_dtype)
    torch.testing.assert_close(idx, ref_idx, rtol=0, atol=0)
    assert torch.equal(w, ref_w)
    assert torch.equal(act[:n], x) and torch.equal(sf[:n], xsf)
    assert (act[n:] == 0x77).all() and (sf[n:] == 0x66).all(), (
        "activation rows past n are not written"
    )


def test_routing_only_form():
    slots = torch.randint(0, 400, (5, TOP_K), device=DEV, dtype=torch.int32)
    weights = torch.rand(5, TOP_K, device=DEV)
    idx = megamoe_topk_idx_buffer(64, TOP_K, DEV).fill_(12345)
    w = torch.full((64, TOP_K), 9.0, dtype=torch.float32, device=DEV)
    megamoe_stage_inputs(slots, weights, idx, w)
    assert torch.equal(idx[:5], slots) and (idx[5:] == -1).all()
    assert torch.equal(w[:5], weights) and (w[5:] == 0).all(), (
        "the routing-only form stages the weights too"
    )


@pytest.mark.parametrize(
    "cell", megamoe_token_buckets.CELLS, ids=[c.why[:44] for c in megamoe_token_buckets.CELLS]
)
def test_token_buckets_cells(cell, certifying):  # noqa: F811
    certifying(megamoe_token_buckets)
    args = (cell.spec["max_num_tokens"], cell.spec.get("sm_version", 103))
    assert megamoe_token_buckets(*args) == list(cell.spec["expected"])
    assert megamoe_token_buckets.reference(*args) == list(cell.spec["expected"])


def test_the_ladder_matches_the_engines():
    from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import MegaMoECuteDsl

    sm = 107 if torch.cuda.get_device_capability() == (10, 7) else 103
    for n in (0, 1, 150, 256, 320, 1024, 1280, 5000):
        assert megamoe_token_buckets(n, sm) == MegaMoECuteDsl._resolve_maxt_buckets(
            n, flash_decode=False
        )


def test_pick_bucket_is_the_smallest_fit_and_raises_past_the_top():
    ladder = [256, 1024, 1280]
    assert [megamoe_pick_bucket(ladder, n) for n in (0, 1, 256, 257, 1024, 1025, 1280)] == [
        256, 256, 256, 1024, 1024, 1280, 1280,
    ]  # fmt: skip
    with pytest.raises(RuntimeError):
        megamoe_pick_bucket(ladder, 1281)


def test_shared_workspace_probe_depends_on_the_launch_problem():
    """A workspace sized for the wrong problem is written out of bounds: the probe must see every
    argument that changes the kernel."""
    kw = dict(
        world_size=4, num_topk=6, num_experts_per_rank=34, hidden_size=5120,
        intermediate_size=2304, gate_up_clamp=10.0,
    )  # fmt: skip
    small, _ = megamoe_shared_workspace_bytes(max_tokens_per_rank=256, **kw)
    large, _ = megamoe_shared_workspace_bytes(max_tokens_per_rank=1024, **kw)
    assert small > 0 and large > small, "the workspace grows with the bucket"
    if torch.cuda.get_device_capability() != (10, 7):
        lowp, _ = megamoe_shared_workspace_bytes(
            max_tokens_per_rank=256, combine_format="32e4m3xe8m0", **kw
        )
        assert lowp != small, "the combine wire format changes the workspace"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the expert-path routing plan on its cells: every entry the kernel writes, bit for bit against the
counting-sort reference (the plan is index arithmetic, so bit-identity is its contract)."""

import zlib

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.kernels.moe.plan import (  # noqa: E501, E402
    RoutingPlan,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe.k3_routing_plan import (  # noqa: E501, E402
    k3_moe_routing_plan,
)

__extra_import_path__ = ["../../../..", "."]
from _moe_inputs import TOP_K, generator, random_routing, sm107  # noqa: E402
from _validating import validating  # noqa: E402

pytestmark = sm107()


@pytest.mark.parametrize(
    "cell", k3_moe_routing_plan.CELLS, ids=[c.why[:40] for c in k3_moe_routing_plan.CELLS]
)
def test_routing_plan_cells(cell) -> None:
    rows, tile, local = cell.spec["rows"], cell.spec["tile_n"], cell.spec["local"]
    gen = generator(zlib.crc32(cell.why.encode()))
    ids, _ = random_routing(rows, gen, unused_every=cell.spec["unused"])
    offset = local * 3
    plan = RoutingPlan.empty(torch.device("cuda"), rows, local, tile)
    with validating(k3_moe_routing_plan):
        k3_moe_routing_plan(ids, offset, local, plan)
    ref = k3_moe_routing_plan.reference(ids, offset, local, plan)
    total = int(ref["total_num_padded_tokens"])
    tiles = int(ref["num_non_exiting_tiles"])
    written = {
        "expert_counts": plan.expert_counts,
        "expert_offsets": plan.expert_offsets,
        "permuted_idx_to_expanded_idx": plan.permuted_idx_to_expanded_idx[:total],
        "expanded_idx_to_permuted_idx": plan.expanded_idx_to_permuted_idx[: rows * TOP_K],
        "tile_idx_to_expert_idx": plan.tile_idx_to_expert_idx[:tiles],
        "tile_idx_to_mn_limit": plan.tile_idx_to_mn_limit[:tiles],
        "num_non_exiting_tiles": plan.num_non_exiting_tiles,
        "total_num_padded_tokens": plan.total_num_padded_tokens,
    }
    for name, got in written.items():
        assert torch.equal(got, ref[name]), f"{name} differs"

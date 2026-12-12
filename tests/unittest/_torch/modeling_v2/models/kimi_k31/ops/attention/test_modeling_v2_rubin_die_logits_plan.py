# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the rubin_die_logits_plan entry (the die-aware logits' per-die plan, Rubin).

Every cell's plan is gated against the entry's reference: each die's page list, its physical pages,
the key counts and the schedule over the die's SMs, exactly.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_die_logits_plan import (
    allocate_plan,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_die_logits_plan import (
    build_rubin_die_logits_plan as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../..", ".", "../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="the die-aware plan needs Rubin's two locality domains",
)


def _build(spec, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    page = spec["tokens_per_block"]
    lo, hi = spec["lens"]
    lens = torch.randint(lo, hi + 1, (spec["batch"],), generator=gen, dtype=torch.int32)
    pages = [-(-int(n) // page) for n in lens]
    num_pages = sum(pages) + 8
    perm = torch.randperm(num_pages, generator=gen)
    table = torch.zeros(spec["batch"], max(pages), dtype=torch.int32)
    used = 0
    for b, n in enumerate(pages):
        table[b, :n] = perm[used : used + n].to(torch.int32)
        used += n
    layout = spec["die_layout"]
    if layout == "random":
        page_die = torch.randint(0, 2, (num_pages,), generator=gen)
    elif layout == "halves":
        page_die = (torch.arange(num_pages) >= num_pages // 2).long()
    else:
        page_die = torch.zeros(num_pages, dtype=torch.long)
    plan = allocate_plan(spec["batch"], max(pages), torch.cuda.current_device())
    return dict(
        block_table=table.cuda(),
        context_lens=lens.cuda(),
        page_die=page_die.to(torch.int32).cuda(),
        tokens_per_block=page,
        plan=plan,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=len(cell.why))
    plan = op(**args)
    ref = op.reference(**args)
    torch.cuda.synchronize()
    page = args["tokens_per_block"]
    for d, sms in enumerate(plan.die_sms):
        counts = ref["context_lens"][d]
        assert plan.context_lens[d, : len(counts)].tolist() == counts
        for b, count in enumerate(counts):
            n = count // page
            assert plan.page_pos[d, b, :n].tolist() == ref["page_pos"][d][b]
            assert plan.block_table[d, b, :n].tolist() == ref["block_table"][d][b]
        schedule = [tuple(r) for r in plan.schedule_meta[d, : sms + 1].tolist()]
        assert schedule == ref["schedule_meta"][d]

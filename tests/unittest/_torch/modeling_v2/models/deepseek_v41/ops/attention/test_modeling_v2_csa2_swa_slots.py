# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`csa2_swa_slots` (the engine's SWA slot kernel) against its reference on every cell: exact, slot for slot."""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_swa_slots import (  # noqa: E501
    csa2_swa_slots,
    csa2_swa_table_descriptors,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 3), (10, 7), (12, 0)),
    reason="the slot kernel is certified on sm_103, sm_107 (one row per CTA up to 16 rows) and sm_120",
)


# ---- csa2_swa_slots ----


def _slot_inputs(spec, gen):
    layers, swa_layers, nreq, rows, window = (
        spec[k] for k in ("layers", "swa_layers", "nreq", "rows", "window")
    )
    start = spec["start"]
    if start == "random":
        start = torch.randint(0, 3000, (nreq,), generator=gen, device=DEV).tolist()
    blocks = 40
    tables = torch.stack(
        [
            torch.randperm(nreq * blocks + 7, generator=gen, device=DEV)[: nreq * blocks]
            .view(nreq, blocks)
            .int()
            for _ in range(swa_layers)
        ]
    )
    # the live pages of a request are the ones its window touches; the rest is unmapped (-1)
    live = torch.zeros(nreq, blocks, dtype=torch.bool, device=DEV)
    pos = []
    for r in range(nreq):
        for j in range(rows):
            pos.append(start[r] + j)
        live[r, max(0, (start[r] - 127) // 128) : (start[r] + rows) // 128 + 1] = True
    tables = torch.where(live[None], tables, torch.full_like(tables, -1))
    if spec["start"] == "random":  # also an unmapped page inside some windows
        tables[:, ::7, 0] = -1
    pos = torch.tensor(pos, dtype=torch.int32, device=DEV)
    rid = torch.arange(nreq, device=DEV).repeat_interleave(rows)
    ratios = torch.tensor(
        [0, 0] + [2] * 6 + [1] * (layers - 8) if layers >= 8 else [2] * layers,
        dtype=torch.int32,
        device=DEV,
    )[:layers]
    floors = torch.zeros(nreq, dtype=torch.int64, device=DEV)
    return pos, rid, tables.contiguous(), ratios, floors, window


@pytest.mark.parametrize(
    "cell", csa2_swa_slots.CELLS, ids=[c.why[:48] for c in csa2_swa_slots.CELLS]
)
def test_swa_slots_cells(cell, certifying):  # noqa: F811
    certifying(csa2_swa_slots)
    pos, rid, tables, ratios, floors, window = _slot_inputs(cell.spec, gen_for(cell))
    desc = csa2_swa_table_descriptors(tables)
    args = (pos, rid, tables, desc, ratios, floors, window, 128, cell.spec.get("row_cta_rows", 0))
    with validating(csa2_swa_slots):
        got = csa2_swa_slots(*args)
    ref = csa2_swa_slots.reference(*args)
    for name, g, r in zip(("reads", "writes", "visible"), got, ref):
        assert g.shape == r.shape and g.dtype == torch.int64, name
        assert torch.equal(g, r), name
    reads = got[0]
    assert (reads == -1).any() and (reads >= 0).any(), (
        "the cell must exercise mapped and unmapped rows"
    )

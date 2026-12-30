# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the csa2_indexer_split_row entries (block selection, grouped consumer top-k): each entry on its CELLS
against its reference, bit for bit (both kernels are exact, lowest-column ties); the block selection's publication is
`publish_candidates`' over the same logits. The block selection's K4B cells (the SM107 dep16 decode's shapes) run on
SM107, its other cells on SM103. The consumer top-k runs on SM103 and SM107 (where above 64 rows it is the grouped
kernel); its `ties` cells draw scores on a coarse grid.
"""

import pytest
import torch
from _v41_util import DEV, IS_SM103, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_candidates import (  # noqa: E402,E501
    publish_candidates,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_split_row import (  # noqa: E402,E501
    csa2_block_select,
    csa2_sparse_logits_topk,
)

SM103 = pytest.mark.skipif(
    not IS_SM103, reason="the CSA2 block selection is certified on sm_103 only"
)
SM107 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the K4B block selection is the SM107 dep16 decode's",
)
TOPK = 512


def _set_agreement(a, b):
    """Share of `b`'s live (>= 0) entries per row that `a`'s row also holds (counted exactly: a float mean over
    more than 2^24 entries can fall short of 1 when every entry agrees)."""
    rows = torch.arange(a.shape[0], device=a.device).unsqueeze(-1) << 32
    av = (a.long() + rows)[a >= 0]
    bv = (b.long() + rows)[b >= 0]
    return int(torch.isin(bv, av).sum()) / bv.numel() if bv.numel() else 1.0


_PRIME = 1000003  # above every cell's padded width


def _select_inputs(rows, width, gen, page=64):
    """Logits with 256-column aligned rows, visible lengths (some short), page validity with holes (drawn per `page`
    columns: a table block of 128 // ratio keys), and the split-row kernel's 32-column maxima of the visible columns.
    Each row's logits are a random permutation of distinct exact fp32 values (`(a * column + b) mod p`, scaled by
    2^-20), so no two blocks tie at a block maximum: random normal logits do, and the publication's two selectors
    break such ties differently."""
    ld = -(-width // 256) * 256
    assert ld < _PRIME
    a = torch.randint(1, _PRIME, (rows, 1), generator=gen, device=DEV)
    b = torch.randint(0, _PRIME, (rows, 1), generator=gen, device=DEV)
    cols = torch.arange(ld, device=DEV)
    logits = ((a * cols + b) % _PRIME).float().mul_(2.0**-20)[:, :width]
    visible = torch.randint(0, width + 1, (rows,), generator=gen, device=DEV, dtype=torch.int32)
    visible[::5] = torch.randint(
        1, 600, (len(visible[::5]),), generator=gen, device=DEV, dtype=torch.int32
    )
    valid = (
        torch.rand(rows, -(-width // page) + 3, generator=gen, device=DEV) > 0.05
    ).repeat_interleave(page // 64, dim=1)
    cols = torch.arange(width, device=DEV)
    masked = logits.masked_fill(cols >= visible.long().unsqueeze(-1), float("-inf"))
    masked = torch.nn.functional.pad(masked, (0, ld - width), value=float("-inf"))
    bm = masked.view(rows, ld // 32, 32).amax(-1).contiguous()
    return logits, bm, valid, visible


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(c, marks=SM107 if c.spec.get("k4") else SM103, id=c.why[:40])
        for c in csa2_block_select.CELLS
    ],
)
def test_block_select_cells(cell, certifying, monkeypatch):  # noqa: F811
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import block_select, sm103_support

    s, gen = cell.spec, gen_for(cell)
    rows, width, pk = s["rows"], s["width"], s["publish"]
    if not block_select.block_select_supported(width, TOPK, pk):
        monkeypatch.delenv(sm103_support.DISABLE_SM103_INDEXER_ENV, raising=False)
        monkeypatch.setattr(block_select, "_SM103_AT_LOAD", {})
        if not block_select.sm103_block_select_available(torch.device(DEV)):
            pytest.skip("This cell requires a build with native SM103 BlockSelect")
    certifying(csa2_block_select)
    logits, bm, valid, visible = _select_inputs(rows, width, gen, 128 // s.get("ratio", 2))
    pub = None
    if pk:
        cw = 8 * pk
        pub = (
            torch.empty(rows, cw, dtype=torch.int32, device=DEV),
            torch.empty(rows, cw // 8, dtype=torch.int32, device=DEV),
            torch.empty(rows, dtype=torch.int32, device=DEV),
        )
    got = csa2_block_select(logits, bm, valid, visible, TOPK, pub, pk)
    ref = csa2_block_select.reference(logits, bm, valid, visible, TOPK, pub, pk)
    assert torch.equal(got, ref)
    if not pk:
        return
    # the publication: `publish_candidates` over the same logits (table / rid unused with `valid` given)
    one = torch.zeros(1, 1, dtype=torch.int32, device=DEV)
    rid = torch.zeros(rows, dtype=torch.long, device=DEV)
    positions, _, counts = publish_candidates(
        logits, one, rid, 1, visible, 8, pk, valid.contiguous()
    )
    assert torch.equal(pub[2], counts.view(-1))
    assert _set_agreement(pub[0], positions) == 1.0, (
        "block selection publishes the candidate blocks"
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="the consumer top-k is certified on sm_103 and sm_107",
)
@pytest.mark.parametrize(
    "cell", csa2_sparse_logits_topk.CELLS, ids=[c.why[:40] for c in csa2_sparse_logits_topk.CELLS]
)
def test_sparse_logits_topk_cells(cell, certifying):  # noqa: F811
    certifying(csa2_sparse_logits_topk)
    s, gen = cell.spec, gen_for(cell)
    rows, width = s["rows"], s["width"]
    if s.get("ties"):  # a coarse grid: many equal scores at the k-th place
        scores = (
            torch.randint(-300, 300, (rows, width), generator=gen, device=DEV).float() / 16
        ).bfloat16()
    else:
        scores = torch.randn(rows, width, generator=gen, device=DEV).bfloat16()
    hi = 1200 if s.get("short") else width + 1
    counts = torch.randint(1, hi, (rows,), generator=gen, device=DEV, dtype=torch.int32)
    positions = torch.sort(
        torch.randint(0, 1 << 20, (rows, width), generator=gen, device=DEV), dim=-1
    ).values.int()
    got = csa2_sparse_logits_topk(scores, counts, positions, TOPK)
    assert torch.equal(got, csa2_sparse_logits_topk.reference(scores, counts, positions, TOPK))


# ---- the dispatch rules against the engine's ------------------------------------------------------------------


# ---- the decode op -------------------------------------------------------------------------------------------

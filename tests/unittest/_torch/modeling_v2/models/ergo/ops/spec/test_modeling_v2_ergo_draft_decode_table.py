# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drafter's once-per-step decode page table against the expansion each layer would make."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.spec.ergo_draft_decode_table import (
    ergo_draft_decode_table as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="certified on sm_103",
)

PAGES = 48
WIDTH = 40


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_ergo_draft_decode_table(cell, certifying):  # noqa: F811
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen_prepared_decode import (
        trtllm_gen_batch_decode_with_kv_cache,
    )

    certifying(op)
    batch, heads, kv_heads = cell.spec["batch"], cell.spec["heads"], cell.spec["kv_heads"]
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(cell.seed_base())
    # Five layer views of one pool; ragged views start at other pages and hold fewer of them.
    pool = torch.zeros((5 * PAGES, 2, kv_heads, 32, 128), dtype=torch.bfloat16, device=device)
    skew = 1 if cell.spec.get("ragged_pools") else 0
    pools = [pool[i * (PAGES + skew) : (i + 1) * PAGES] for i in range(5)]
    pages = min(view.shape[0] for view in pools)
    table = torch.randint(0, pages, (batch, WIDTH), generator=gen, device=device, dtype=torch.int32)
    lengths = torch.randint(
        9, 32 * WIDTH, (batch,), generator=gen, device=device, dtype=torch.int32
    )
    query = torch.randn((8 * batch, heads, 128), generator=gen, device=device).bfloat16()
    ops = SimpleNamespace(batch_decode_with_kv_cache=trtllm_gen_batch_decode_with_kv_cache)
    out = op(ops, query, pools, table, lengths)
    assert out is not table, "the five views share one page layout"
    assert torch.equal(out, op.reference(ops, query, pools, table, lengths))

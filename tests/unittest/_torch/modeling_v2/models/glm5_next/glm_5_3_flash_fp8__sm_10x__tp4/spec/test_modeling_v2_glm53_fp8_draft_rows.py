# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the glm5_next fp8 tp4 draft-loop bookkeeping entries (``ops/spec``) and the generation row schedule
(``ops/attention/generation_rows``): integer and copy ops, each gated bitwise against the torch expression it
replaces."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.attention.generation_rows import (  # noqa: E501
    generation_rows,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.spec.draft_rows import (  # noqa: E501
    next_new_tokens,
    step0_rows,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.spec.window_embedding import (  # noqa: E501
    window_embedding,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="the glm5_next fp8 tp4 entries are certified on sm_100 and sm_103",
)

DEV = "cuda"


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


@pytest.mark.parametrize("cell", step0_rows.CELLS, ids=[c.why for c in step0_rows.CELLS])
def test_step0_rows_cells(cell):
    spec = cell.spec
    g = _gen(1)
    batch = spec["num_contexts"] + spec["num_gens"]
    seq_lens = torch.randint(1, 2000, (batch + 3,), dtype=torch.int32, device=DEV, generator=g)
    num_accepted = torch.randint(
        1, spec["width"] + 1, (batch + 3,), dtype=torch.int32, device=DEV, generator=g
    )
    batch_indices = torch.randperm(spec["block"], device=DEV, generator=g).to(torch.int32)
    args = (
        seq_lens,
        num_accepted,
        batch_indices,
        spec["num_contexts"],
        spec["num_gens"],
        spec["width"],
        spec["num_ctx_tokens"],
        spec["block"],
    )
    with validating(step0_rows):
        out = step0_rows(*args)
    assert torch.equal(out, step0_rows.reference(*args))


@pytest.mark.parametrize("cell", next_new_tokens.CELLS, ids=[c.why for c in next_new_tokens.CELLS])
def test_next_new_tokens_cells(cell):
    spec = cell.spec
    g = _gen(2)
    batch, d = spec["batch"], spec["num_draft"]
    accepted = torch.randint(
        0, 154880, (spec["block"], spec["width"]), dtype=torch.int32, device=DEV, generator=g
    )
    drafts = torch.randint(0, 154880, (batch, d), dtype=torch.int32, device=DEV, generator=g)
    batch_indices = torch.randperm(spec["block"], device=DEV, generator=g).to(torch.int32)
    num_accepted = torch.randint(1, d + 2, (batch,), dtype=torch.int32, device=DEV, generator=g)
    args = (accepted, drafts, batch_indices, batch, num_accepted, spec["block"])
    with validating(next_new_tokens):
        out = next_new_tokens(*args)
    assert torch.equal(out, next_new_tokens.reference(*args))


@pytest.mark.parametrize("cell", generation_rows.CELLS, ids=[c.why for c in generation_rows.CELLS])
def test_generation_rows_cells(cell):
    spec = cell.spec
    g = _gen(3)
    requests, tokens, pages = spec["requests"], spec["tokens"], spec["pages"]
    # A row slice of a wider batch's tables and lengths, as a step's generation slice is.
    kv = torch.randint(tokens, 65536, (requests + 2,), dtype=torch.int32, device=DEV, generator=g)[
        2:
    ]
    tables = torch.randint(
        0, 1 << 40, (requests + 2, pages), dtype=torch.int64, device=DEV, generator=g
    )[2:]
    with validating(generation_rows):
        out = generation_rows(kv, tables, tokens)
    ref = generation_rows.reference(kv, tables, tokens)
    for o, r in zip(out, ref):
        assert o.dtype == r.dtype and torch.equal(o, r)
    if tokens == 1:
        assert out[2] is tables


@pytest.mark.parametrize(
    "cell", window_embedding.CELLS, ids=[c.why for c in window_embedding.CELLS]
)
def test_window_embedding_cells(cell):
    spec = cell.spec
    g = _gen(4)
    table = torch.randn(spec["vocab"], spec["hidden"], device=DEV, generator=g).to(torch.bfloat16)
    ids = torch.randint(
        0, spec["vocab"], (spec["rows"],), dtype=torch.int32, device=DEV, generator=g
    )
    for r in spec["holes"]:
        ids[r] = -1
    snapshot = ids.clone()
    with validating(window_embedding):
        out = window_embedding(ids, table)
    assert torch.equal(out, window_embedding.reference(ids, table))
    assert torch.equal(ids, snapshot), "the ids are only read"

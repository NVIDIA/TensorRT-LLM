# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 cute_dsl_fp8_paged_mqa_logits_pdl entry (the PDL launch of the CuTe
DSL paged logits).

The keys live on random physical pages of a [pages, P, 1, 132] cache view; the schedule comes from
DeepGEMM's schedule builder over the cell's atom rows, as the K3.1 DSA metadata builds it. Only
each row's causal keys are compared with the entry's reference. A native tile of the plain entry is
also checked on every row over all of its request's keys, which the Helix key shard reads.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.cute_dsl_fp8_paged_mqa_logits import (
    cute_dsl_fp8_paged_mqa_logits as op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.cute_dsl_fp8_paged_mqa_logits import (
    cute_dsl_fp8_paged_mqa_logits_pdl as pdl_op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.cute_dsl_fp8_paged_mqa_logits import (
    logits_row_stride,
)
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_dsa_inputs as inputs  # noqa: E402
from _k31_utils import sample_cells  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = inputs.on_sm103

#: A boundary and a typical cell of ``pdl_op.CELLS``.
_CELLS = sample_cells(pdl_op.CELLS, size_key="batch")[:2]


_SENTINEL = 12345.0


def _out(rows: int, max_context_len: int) -> torch.Tensor:
    """A sentinel-filled caller buffer and the [rows, max_context_len] view the op takes."""
    stride = logits_row_stride(max_context_len)
    base = torch.full((rows + 1, stride), _SENTINEL, dtype=torch.float32, device="cuda")
    return base[:rows, :max_context_len]


def _build(spec, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    batch, next_n = spec["batch"], spec["next_n"]
    lo, hi = spec["context_lens"]
    lens = torch.randint(lo, hi + 1, (batch,), generator=gen, dtype=torch.int32)
    kv_cache, table = inputs.paged_cache(
        lens.tolist(), spec["tokens_per_block"], spec["data"], gen, spec["page_stride_pad"]
    )
    atoms = spec["num_next_n_atoms"]
    if atoms > 1:
        offsets = torch.tensor(inputs.atom_ctx_offsets(next_n, atoms), dtype=torch.int32)
        schedule_lens = (lens[:, None] - offsets).reshape(-1, 1)
    else:
        schedule_lens = lens.reshape(-1, 1)
    schedule = get_paged_mqa_logits_metadata(
        schedule_lens.cuda(), inputs.SCHEDULE_BLOCK_KV, inputs.num_sms()
    )
    q = inputs.queries(batch * next_n, spec["data"], gen).view(
        batch, next_n, inputs.NUM_INDEX_HEADS, inputs.HEAD_DIM
    )
    return dict(
        q=q,
        kv_cache=kv_cache,
        weights=inputs.weights(batch * next_n, spec["data"], gen),
        context_lens=lens.cuda(),
        block_table=table,
        schedule_meta=schedule,
        max_context_len=spec["max_context_len"],
        num_next_n_atoms=atoms,
        atom=spec["atom"],
        out=_out(batch * next_n, spec["max_context_len"]),
    )


@pytest.mark.parametrize("cell", _CELLS, ids=[c.why[:48] for c in _CELLS])
def test_pdl_certified_cells(cell, certifying):  # noqa: F811
    certifying(pdl_op)
    args = _build(cell.spec, inputs.seed_of(cell))
    out = pdl_op(**args)
    ref = pdl_op.reference(**args)
    torch.cuda.synchronize()
    causal = torch.isfinite(ref)
    if cell.spec["data"] == "int":
        assert torch.equal(out[causal], ref[causal])
    else:
        inputs.check_paged_logits(out, ref, args, args["q"].shape[1], args["context_lens"])


@pytest.mark.parametrize("next_n", [1, 5, 8])
def test_native_tile_scores_every_row_over_all_the_request_keys(next_n, certifying):  # noqa: F811
    """A native tile reads a request's keys once for all its rows, so every row holds its logits over all of
    them, past its causal end too. The Helix key shard relies on it: it scores a verify window as one tile over
    this rank's keys of the request, and a row's bound among those is not the tile's causal end. With a request
    of fewer keys than the window has rows, and one without keys."""
    certifying(op)
    gen = torch.Generator().manual_seed(next_n)
    lens = torch.tensor([3000, 130, 2, 0, 700], dtype=torch.int32)
    batch, width = lens.numel(), 4096
    kv_cache, table = inputs.paged_cache(lens.tolist(), 64, "int", gen)
    args = dict(
        q=inputs.queries(batch * next_n, "int", gen).view(
            batch, next_n, inputs.NUM_INDEX_HEADS, inputs.HEAD_DIM
        ),
        kv_cache=kv_cache,
        weights=inputs.weights(batch * next_n, "int", gen),
        context_lens=lens.cuda(),
        block_table=table,
        schedule_meta=get_paged_mqa_logits_metadata(
            lens.reshape(-1, 1).cuda(), inputs.SCHEDULE_BLOCK_KV, inputs.num_sms()
        ),
        max_context_len=width,
        num_next_n_atoms=1,
        atom=None,
        out=_out(batch * next_n, width),
    )
    out = op(**args)
    # Each row as a request of its own: the reference then covers all the keys of the row's request.
    per_row = dict(
        args,
        q=args["q"].view(batch * next_n, 1, inputs.NUM_INDEX_HEADS, inputs.HEAD_DIM),
        context_lens=args["context_lens"].repeat_interleave(next_n),
        block_table=table.repeat_interleave(next_n, dim=0),
    )
    ref = op.reference(**per_row)
    torch.cuda.synchronize()
    covered = torch.isfinite(ref)
    assert torch.equal(out[covered], ref[covered])


@pytest.mark.parametrize(("batch", "next_n"), [(1, 8), (4, 6)])
def test_sharded_score_release_preserves_all_rows(batch, next_n):
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    spec = dict(
        pdl_op.CELLS[0].spec,
        batch=batch,
        next_n=next_n,
        context_lens=(4097, 4097),
        max_context_len=4224,
    )
    args = _build(spec, 17818)
    output = _out(batch * next_n, spec["max_context_len"])
    pdl_op(**args)
    baseline = args["out"].clone()
    candidate = {**args, "out": output}
    with validating(pdl_op):
        pdl_op(**candidate, release_for_key_shard=True, two_stage_kv=next_n == 6)
    valid = torch.isfinite(pdl_op.reference(**args))
    assert torch.equal(output[valid], baseline[valid])

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pdl_op(**candidate, release_for_key_shard=True, two_stage_kv=next_n == 6)
    args["q"].view(torch.uint8).bitwise_xor_(128)
    pdl_op(**args)
    graph.replay()
    assert torch.equal(output[valid], args["out"][valid])

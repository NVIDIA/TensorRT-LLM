# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU reference and guard tests for `ops/dspark/ctx_ops.py`."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.ctx_ops import (
    compute_gen_ctx_positions,
    fused_spec_offsets_op,
    prepare_next_new_tokens,
    scatter_context_latents,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires VR200/SM107",
)


@pytest.mark.parametrize(
    "cell",
    scatter_context_latents.CELLS,
    ids=[c.why[:48] for c in scatter_context_latents.CELLS],
)
def test_scatter_context_latents_cells(cell, certifying) -> None:  # noqa: F811
    certifying(scatter_context_latents)
    spec = cell.spec
    n_tok = spec["num_tokens"]
    n_layers = spec["num_layers"]
    dim = spec["head_dim"]
    page_size = spec["page_size"]
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    latent = torch.randn(n_tok, n_layers, dim, device="cuda", generator=gen).to(torch.bfloat16)
    num_rows = 2
    max_pages = 8
    pools = [
        torch.full(
            (num_rows * max_pages, 1, 1, page_size, dim),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        for _ in range(n_layers)
    ]
    pool_ptrs = torch.tensor([p.data_ptr() for p in pools], dtype=torch.int64, device="cuda")
    table = (
        torch.randperm(num_rows * max_pages, device="cuda", generator=gen)
        .reshape(num_rows, max_pages)
        .to(torch.int32)
    )
    rows = torch.arange(n_tok, dtype=torch.int64, device="cuda") % num_rows
    positions = torch.arange(n_tok, dtype=torch.int64, device="cuda")
    ref_pools = scatter_context_latents.reference(
        latent, pools, pool_ptrs, rows, positions, table, page_size
    )
    scatter_context_latents(latent, pools, pool_ptrs, rows, positions, table, page_size)
    for got, want in zip(pools, ref_pools):
        torch.testing.assert_close(got, want, rtol=0.0, atol=0.0, equal_nan=True)


@pytest.mark.parametrize(
    "cell",
    compute_gen_ctx_positions.CELLS,
    ids=[c.why[:48] for c in compute_gen_ctx_positions.CELLS],
)
def test_compute_gen_ctx_positions_cells(cell, certifying) -> None:  # noqa: F811
    certifying(compute_gen_ctx_positions)
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    slots = torch.randperm(spec["num_slots"], device="cuda", generator=gen)[: spec["num_gens"]]
    ctx_len = torch.randint(0, 4096, (spec["num_slots"],), device="cuda", generator=gen)
    got = compute_gen_ctx_positions(slots, ctx_len, spec["width"])
    want = compute_gen_ctx_positions.reference(slots, ctx_len, spec["width"])
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    "cell",
    prepare_next_new_tokens.CELLS,
    ids=[c.why[:48] for c in prepare_next_new_tokens.CELLS],
)
def test_prepare_next_new_tokens_cells(cell, certifying) -> None:  # noqa: F811
    certifying(prepare_next_new_tokens)
    spec = cell.spec
    bsz, k = spec["batch_size"], spec["draft_len"]
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    accepted = torch.randint(
        0, 204800, (bsz, k + 1), dtype=torch.int32, device="cuda", generator=gen
    )
    next_draft = torch.randint(0, 204800, (bsz, k), dtype=torch.int32, device="cuda", generator=gen)
    num_acc = torch.randint(0, k + 2, (bsz,), dtype=torch.int32, device="cuda", generator=gen)
    got = prepare_next_new_tokens(accepted, next_draft, num_acc, bsz)
    want = prepare_next_new_tokens.reference(accepted, next_draft, num_acc, bsz)
    assert torch.equal(got, want)
    if spec.get("graph"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g = prepare_next_new_tokens(accepted, next_draft, num_acc, bsz)
        num_acc.copy_(
            torch.randint(1, k + 2, (bsz,), dtype=torch.int32, device="cuda", generator=gen)
        )
        graph.replay()
        assert torch.equal(
            out_g, prepare_next_new_tokens.reference(accepted, next_draft, num_acc, bsz)
        )


@pytest.mark.parametrize(
    "cell",
    fused_spec_offsets_op.CELLS,
    ids=[c.why[:48] for c in fused_spec_offsets_op.CELLS],
)
def test_fused_spec_offsets_cells(cell, certifying) -> None:  # noqa: F811
    certifying(fused_spec_offsets_op)
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    pos = torch.randint(
        0, 1000, (spec["n_pos"],), dtype=spec["pos_dtype"], device="cuda", generator=gen
    )
    pos_off = torch.randint(
        -4, 5, (spec["n_pos"],), dtype=spec["pos_dtype"], device="cuda", generator=gen
    )
    kv = torch.randint(
        0, 1000, (spec["n_kv"],), dtype=spec["kv_dtype"], device="cuda", generator=gen
    )
    kv_off = torch.randint(
        -4, 5, (spec["n_kv"],), dtype=spec["kv_dtype"], device="cuda", generator=gen
    )
    want_pos, want_kv = fused_spec_offsets_op.reference(pos, pos_off, kv, kv_off)
    assert fused_spec_offsets_op(pos, pos_off, kv, kv_off) is True
    assert torch.equal(pos, want_pos)
    assert torch.equal(kv, want_kv)


def test_ctx_ops_guards() -> None:
    with validating(compute_gen_ctx_positions), pytest.raises(ValueError, match="positive"):
        compute_gen_ctx_positions(
            torch.zeros(2, dtype=torch.int64, device="cuda"),
            torch.zeros(4, dtype=torch.int64, device="cuda"),
            0,
        )
    with validating(prepare_next_new_tokens), pytest.raises(ValueError, match="below batch_size"):
        prepare_next_new_tokens(
            torch.zeros((1, 4), dtype=torch.int32, device="cuda"),
            torch.zeros((1, 3), dtype=torch.int32, device="cuda"),
            torch.ones((1,), dtype=torch.int32, device="cuda"),
            2,
        )
    assert (
        fused_spec_offsets_op(
            torch.zeros(4, dtype=torch.int32),
            torch.zeros(4, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
        )
        is False
    )

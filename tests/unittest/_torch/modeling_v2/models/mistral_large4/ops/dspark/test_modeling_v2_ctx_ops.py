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
    rebase_ctx_block_tables,
    scatter_context_latents,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="requires GB300/SM103 or VR200/SM107",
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


@pytest.mark.parametrize(
    "cell",
    rebase_ctx_block_tables.CELLS,
    ids=[c.why[:48] for c in rebase_ctx_block_tables.CELLS],
)
def test_rebase_ctx_block_tables_cells(cell, certifying) -> None:  # noqa: F811
    certifying(rebase_ctx_block_tables)
    spec = cell.spec
    num_rows, row_offset, num_gens, width = (
        spec["num_rows"],
        spec["row_offset"],
        spec["num_gens"],
        spec["width"],
    )
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    src = torch.randint(
        0, 10000, (num_rows, width), dtype=torch.int32, device="cuda", generator=gen
    )
    dst = torch.full((num_rows, width), -7, dtype=torch.int32, device="cuda")
    base_pages = torch.randint(
        0, max(2, width // 2), (num_gens,), dtype=torch.int32, device="cuda", generator=gen
    )
    want = rebase_ctx_block_tables.reference(src, dst, row_offset, base_pages)
    got = rebase_ctx_block_tables(src, dst, row_offset, base_pages)
    assert got is dst and torch.equal(got, want)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rebase_ctx_block_tables(src, dst, row_offset, base_pages)
    base_pages.copy_(
        torch.randint(
            0, max(2, width), (num_gens,), dtype=torch.int32, device="cuda", generator=gen
        )
    )
    dst.fill_(-7)
    graph.replay()
    assert torch.equal(dst, rebase_ctx_block_tables.reference(src, dst, row_offset, base_pages))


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
    with validating(rebase_ctx_block_tables), pytest.raises(ValueError, match="out of bounds"):
        rebase_ctx_block_tables(
            torch.zeros((2, 16), dtype=torch.int32, device="cuda"),
            torch.zeros((2, 16), dtype=torch.int32, device="cuda"),
            1,
            torch.zeros((2,), dtype=torch.int32, device="cuda"),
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


def test_ctx_ops_bounds_hardening() -> None:
    page_size = 32
    dim = 576
    n_layers = 3
    pools = [
        torch.zeros((4, 1, 1, page_size, dim), dtype=torch.bfloat16, device="cuda")
        for _ in range(n_layers)
    ]
    pool_ptrs = torch.tensor([p.data_ptr() for p in pools], dtype=torch.int64, device="cuda")
    table = torch.tensor([[0, -1], [2, 99]], dtype=torch.int32, device="cuda")
    latent = torch.ones((4, n_layers, dim), dtype=torch.bfloat16, device="cuda")
    rows = torch.tensor([0, 0, 1, 1], dtype=torch.int64, device="cuda")
    # tok 0: valid (page 0, off 5); tok 1: page=-1; tok 2: pos//page_size >= cols; tok 3: page>=num_pages
    positions = torch.tensor([5, 33, 96, 35], dtype=torch.int64, device="cuda")
    ref_pools = scatter_context_latents.reference(
        latent, pools, pool_ptrs, rows, positions, table, page_size
    )
    scatter_context_latents(latent, pools, pool_ptrs, rows, positions, table, page_size)
    torch.cuda.synchronize()
    for got, want in zip(pools, ref_pools):
        torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

    slots = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    ctx_len = torch.tensor([1022, 1024], dtype=torch.int64, device="cuda")
    got_pos = compute_gen_ctx_positions(slots, ctx_len, 4, max_ctx=1024)
    want_pos = compute_gen_ctx_positions.reference(slots, ctx_len, 4, max_ctx=1024)
    assert torch.equal(got_pos, want_pos)
    assert int(got_pos.max()) == 1023

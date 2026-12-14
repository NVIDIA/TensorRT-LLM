# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for `qsa_paged_sparse_gqa_bf16`, including batch-invariance checks."""

from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import _qsa_splitk_launch_config
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_bf16 import (
    qsa_paged_sparse_gqa_bf16,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()} GPU",
)


def _make_inputs(spec: Mapping[str, Any], seed: int) -> dict[str, Any]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows, heads_q, hkv, head_dim = spec["rows"], spec["heads_q"], spec["hkv"], spec["head_dim"]
    tpb, pages, topk = spec["tokens_per_block"], spec["pages"], spec["topk"]
    slot_pages, layer = spec.get("slot_pages", 2), spec.get("layer", 0)

    pool = (
        torch.randn(
            (pages, slot_pages, hkv, tpb, head_dim),
            generator=gen,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.25
    )
    k_cache, v_cache = pool[:, 2 * layer], pool[:, 2 * layer + 1]
    q = (
        torch.randn((rows, heads_q, head_dim), generator=gen, dtype=torch.bfloat16, device="cuda")
        * 0.25
    )

    num_reqs = max(2, rows)
    table_width = 8
    block_table = torch.randint(
        0, pages, (num_reqs, table_width), generator=gen, dtype=torch.int32, device="cuda"
    )
    request_indices = torch.arange(rows, dtype=torch.int32, device="cuda") % num_reqs
    selected = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
    max_pos = table_width * tpb
    for r in range(rows):
        n_valid = max(1, min(topk, 17 + 29 * r))
        selected[r, :n_valid] = torch.randint(
            0, max_pos, (n_valid,), generator=gen, dtype=torch.int32, device="cuda"
        )
    return dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=block_table,
        selected_tokens=selected,
        request_indices=request_indices,
        tokens_per_block=tpb,
        softmax_scale=head_dim**-0.5,
        batch_invariant=spec["batch_invariant"],
    )


@pytest.mark.parametrize("cell", qsa_paged_sparse_gqa_bf16.CELLS, ids=lambda c: c.why)
def test_certified_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    certifying(qsa_paged_sparse_gqa_bf16)
    args = _make_inputs(cell.spec, zlib.crc32(cell.why.encode()))
    with true_fp32_matmul():
        actual = qsa_paged_sparse_gqa_bf16(**args)
        expected = qsa_paged_sparse_gqa_bf16.reference(**args)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


def test_batch_invariant_matches_single_row_bitwise() -> None:
    args = _make_inputs(qsa_paged_sparse_gqa_bf16.CELLS[1].spec, seed=42)
    batched = qsa_paged_sparse_gqa_bf16(**args)
    for r in range(args["q"].shape[0]):
        single = qsa_paged_sparse_gqa_bf16(
            **{
                **args,
                "q": args["q"][r : r + 1],
                "selected_tokens": args["selected_tokens"][r : r + 1],
                "request_indices": args["request_indices"][r : r + 1],
            }
        )
        assert torch.equal(batched[r : r + 1], single)
    strided_req = torch.stack([args["request_indices"]] * 2, dim=1)[:, 0]
    bad_args = dict(args)
    bad_args["request_indices"] = strided_req
    with pytest.raises(ValueError, match="must be contiguous"):
        qsa_paged_sparse_gqa_bf16(**bad_args)


# MV2-EXCEPTION(unit-test): regression test; leading all-padded (-1) tiles produced NaN in #23484
@pytest.mark.parametrize("batch_invariant", [True, False], ids=["batch_invariant", "splitk"])
def test_leading_padded_tile_matches_reference(batch_invariant: bool) -> None:
    topk = 128 if batch_invariant else 2048
    spec = {**qsa_paged_sparse_gqa_bf16.CELLS[1].spec, "rows": 3, "topk": topk}
    spec["batch_invariant"] = batch_invariant
    if batch_invariant:
        block_n = 64
    else:
        block_n, num_splits, _ = _qsa_splitk_launch_config(
            spec["rows"], spec["hkv"], topk, torch.bfloat16
        )
        assert num_splits > 1
        assert (topk // block_n) // num_splits >= 2
    args = _make_inputs(spec, seed=99)
    # Use nonzero values so collapsing to zero after an all-padded leading tile is unmistakable.
    args["v_cache"].add_(1.5)
    selected = torch.full((3, topk), -1, dtype=torch.int32, device="cuda")
    # Leave split 0's leading tile all-padded (-1) and place a valid token at tile 1's first slot.
    selected[0, block_n] = 5
    # Row 1 remains all-padded (-1) and must return zero.
    selected[2, 0] = 5  # Control with valid entry in the first tile.
    args["selected_tokens"] = selected
    with true_fp32_matmul():
        actual = qsa_paged_sparse_gqa_bf16(**args)
        expected = qsa_paged_sparse_gqa_bf16.reference(**args)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    assert float(actual[0].abs().max()) > 0.0
    assert torch.equal(actual[1], torch.zeros_like(actual[1]))

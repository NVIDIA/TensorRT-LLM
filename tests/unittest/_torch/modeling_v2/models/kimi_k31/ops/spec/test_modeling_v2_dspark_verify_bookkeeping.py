# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 unit tests for single-request DSpark verification bookkeeping OpWrappers."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_verify_bookkeeping import (
    k31_finish_single_verify,
    k31_prepare_single_verify,
)

__extra_import_path__ = ["../../../..", "../.."]
from _k31_utils import on_sm
from _validating import certifying  # noqa: F401 — needs the path declared above

pytestmark = on_sm(103, reason="DSpark verify bookkeeping entries are certified on sm_103")


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


@pytest.mark.parametrize(
    "cell",
    k31_prepare_single_verify.CELLS,
    ids=[c.why[:48] for c in k31_prepare_single_verify.CELLS],
)
def test_prepare_single_verify_cells(cell, certifying) -> None:  # noqa: F811
    spec = cell.spec
    k = spec["k"]
    width = spec["width"]
    dtype = torch.bfloat16 if spec["dtype"] == "bf16" else torch.float32
    draft_dtype = torch.int64 if spec["draft_dtype"] == "i64" else torch.int32
    seed = zlib.crc32(cell.why.encode()) % 2**31
    g = torch.Generator(device="cuda").manual_seed(seed)

    rows = k + 1 + spec["extra_rows"]
    pad = spec["padded_stride"]
    storage = torch.randn((rows, width + pad), generator=g, device="cuda", dtype=dtype)
    logits = storage[:, :width]
    if spec["is_dummy"]:
        logits[0, ::17] = float("nan")
        logits[1, ::19] = float("inf")
        logits[2, ::23] = -0.0

    drafts = torch.randint(0, 163840, (1, k), generator=g, device="cuda", dtype=draft_dtype)
    dummy = 7
    slots = torch.tensor([dummy if spec["is_dummy"] else 3], device="cuda", dtype=torch.int32)
    offsets = torch.tensor([(1 << 33) + 19, 99], device="cuda", dtype=torch.int64)
    rng_delta = 3 * 32

    certifying(k31_prepare_single_verify)
    got_logits, got_drafts, got_off = k31_prepare_single_verify(
        logits, drafts, slots, offsets, dummy, rng_delta
    )
    ref_logits, ref_drafts, ref_off = k31_prepare_single_verify.reference(
        logits, drafts, slots, offsets, dummy, rng_delta
    )
    assert got_logits.shape == (1, k + 1, width) and got_logits.is_contiguous()
    assert got_drafts.dtype == torch.int32 and got_drafts.is_contiguous()
    assert got_off.dtype == torch.int64 and got_off.shape == (1,)
    assert torch.equal(_bits(got_logits), _bits(ref_logits))
    assert torch.equal(got_drafts, ref_drafts)
    assert torch.equal(got_off, ref_off)


@pytest.mark.parametrize(
    "cell",
    k31_finish_single_verify.CELLS,
    ids=[c.why[:48] for c in k31_finish_single_verify.CELLS],
)
def test_finish_single_verify_cells(cell, certifying) -> None:  # noqa: F811
    spec = cell.spec
    k = spec["k"]
    seed = zlib.crc32(cell.why.encode()) % 2**31
    g = torch.Generator(device="cuda").manual_seed(seed)

    tokens = torch.randint(0, 1000, (1, k + 1), generator=g, device="cuda", dtype=torch.int32)
    counts = torch.tensor([2], device="cuda", dtype=torch.int32)
    drafts = torch.randint(1000, 5000, (1, k), generator=g, device="cuda", dtype=torch.int32)

    ref_tokens = tokens.clone()
    ref_counts = counts.clone()

    mode = spec["mode"]
    if mode == "suffix_only":
        force_params = None
        ref_force = None
        counter = None
        ref_counter = None
    elif mode == "fixed":
        force_params = (spec["base"], spec["maximum"], 0.0, None, None, 0, 0, 1)
        ref_force = force_params
        counter = None
        ref_counter = None
    else:
        pool_size = 1 << 16
        pool = torch.rand((pool_size,), generator=g, device="cuda", dtype=torch.float32)
        counter = torch.tensor((1 << 31) - 1, device="cuda", dtype=torch.int64)
        ref_counter = counter.clone()
        stride = 6007
        force_params = (
            spec["base"],
            spec["maximum"],
            spec["fraction"],
            pool,
            counter,
            stride,
            0,
            pool_size,
        )
        ref_force = (
            spec["base"],
            spec["maximum"],
            spec["fraction"],
            pool,
            ref_counter,
            stride,
            0,
            pool_size,
        )

    certifying(k31_finish_single_verify)
    k31_finish_single_verify(tokens, counts, drafts, force_params)
    k31_finish_single_verify.reference(ref_tokens, ref_counts, drafts, ref_force)
    assert torch.equal(tokens, ref_tokens)
    assert torch.equal(counts, ref_counts)
    if counter is not None:
        assert torch.equal(counter, ref_counter)
        # Advance across the int32 boundary a second time to confirm counter monotonicity.
        k31_finish_single_verify(tokens, counts, drafts, force_params)
        k31_finish_single_verify.reference(ref_tokens, ref_counts, drafts, ref_force)
        assert torch.equal(counts, ref_counts)
        assert torch.equal(counter, ref_counter)

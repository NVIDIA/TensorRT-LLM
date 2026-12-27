# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 tp2 Markov speculative-decoding tail ops: the position-0 Markov embedding (Markov epilogue op) and the
block sampler's per-row parameters (minimax_m31_expand_block_sampling) match the in-tree torch sequences bit for bit
on SM107. The block draft-prob store's minimax_m31_scatter_rows is certified by the DEP sampler glue test."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2 import (  # noqa: E501
        dspark_markov_worker as w1,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.spec import (  # noqa: E501
        m31_markov_epilogue as epi,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.models.modeling_speculative import markov_prev_embeddings
from tensorrt_llm._torch.speculative.interface import _RNG_SLOT_SPAN

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the Markov epilogue and block-sampling ops run on SM107 only",
)


def _same(a, b):
    """Bit for bit, NaN payloads and signed zeros included."""
    bits = {torch.bfloat16: torch.int16, torch.float32: torch.int32}
    return (a.dtype, a.shape) == (b.dtype, b.shape) and torch.equal(
        a.view(bits.get(a.dtype, a.dtype)), b.view(bits.get(b.dtype, b.dtype))
    )


@pytest.fixture(autouse=True)
def _ops_built():
    assert epi.markov_epilogue_op() is not None, "this build lacks the Markov epilogue ops"
    assert getattr(family_ops(), "minimax_m31_expand_block_sampling", None) is not None


def test_markov_embedding_bitwise():
    v, rank = 200064, 256
    w = (torch.randn(v, rank, device="cuda") * 0.05).to(torch.bfloat16)
    w[7, 3], w[11, :] = float("nan"), -0.0
    prev = torch.randint(0, v, (112,), device="cuda")
    prev[:6] = torch.tensor([-1, v, 0, v - 1, 7, 11], device="cuda")
    assert _same(markov_prev_embeddings(prev, w), epi._prev_embeddings(prev, w))


def test_sampling_params_bitwise():
    n, k, ctx = 112, 7, 2
    rows = n + ctx
    meta = SimpleNamespace(
        request_temperatures=torch.rand(rows, device="cuda"),
        request_top_ks=torch.zeros(rows, dtype=torch.int32, device="cuda"),
        request_top_ps=torch.rand(rows, device="cuda"),
        request_min_ps=torch.zeros(rows, device="cuda"),
        request_seeds=torch.randint(0, 2**40, (rows,), device="cuda"),
        request_offsets=torch.randint(0, 2**40, (rows,), device="cuda"),
        rng_draft_slot=lambda step: 4 + step,
    )
    meta.request_temperatures[ctx] = float("nan")
    meta.request_offsets[-1] = 2**63 - 40
    got = w1.S4WorkerMixin()._block_sampling_params(meta, ctx, rows, k)
    sl = slice(ctx, rows)
    step = torch.arange(k, dtype=torch.int64, device="cuda").repeat(n) * _RNG_SLOT_SPAN
    offsets = (
        meta.request_offsets[sl] + meta.rng_draft_slot(0) * _RNG_SLOT_SPAN
    ).repeat_interleave(k) + step
    names = ("temperatures", "top_ks", "top_ps", "min_ps", "seeds")
    ref = [getattr(meta, f"request_{name}")[sl].repeat_interleave(k) for name in names] + [offsets]
    assert all(_same(a, b) for a, b in zip(ref, got, strict=True))

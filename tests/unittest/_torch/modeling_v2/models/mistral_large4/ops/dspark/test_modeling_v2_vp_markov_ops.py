# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU reference and guard tests for `ops/dspark/vp_markov_ops.py`."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.vp_markov_ops import (
    local_argmax_softcap,
    local_sample_softcap,
    rnn_markov_add_local_argmax,
    rnn_markov_reduce_input,
)
from tensorrt_llm._torch.speculative import vocab_parallel as vp

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="requires SM103 or SM107",
)

VOCAB = 204800
RANK = 512
HIDDEN = 6144


@pytest.mark.parametrize(
    "cell",
    local_argmax_softcap.CELLS,
    ids=[c.why[:48] for c in local_argmax_softcap.CELLS],
)
def test_local_argmax_softcap_cells(cell, certifying) -> None:  # noqa: F811
    certifying(local_argmax_softcap)
    spec = cell.spec
    rows, tp_size, rank = spec["rows"], spec["tp_size"], spec["rank"]
    shard = spec["vocab"] // tp_size
    col_base = rank * shard
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    local = (torch.randn(rows, shard, device="cuda", generator=gen) * 8.0).to(torch.bfloat16)
    if spec["softcap"] is not None:
        # Saturation tie within the first split: lowest index must win.
        local[0, :] = 0.0
        local[0, 17] = 300.0
        local[0, 129] = 400.0
    ex = vp._PairExchange(None, tp_size, rank)
    layout = ex.layout(rows, shard, local.device)
    ref = local_argmax_softcap.reference(local, col_base, layout, softcap=spec["softcap"])
    got = local_argmax_softcap(local, col_base, layout, softcap=spec["softcap"])
    assert torch.equal(got, ref)


@pytest.mark.parametrize(
    "cell",
    local_sample_softcap.CELLS,
    ids=[c.why[:48] for c in local_sample_softcap.CELLS],
)
def test_local_sample_softcap_cells(cell, certifying) -> None:  # noqa: F811
    certifying(local_sample_softcap)
    spec = cell.spec
    rows, tp_size, rank = spec["rows"], spec["tp_size"], spec["rank"]
    shard = spec["vocab"] // tp_size
    col_base = rank * shard
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    local = (torch.randn(rows, shard, device="cuda", generator=gen) * 4.0).to(torch.bfloat16)
    temps = torch.full((rows,), spec["temperature"], dtype=torch.float32, device="cuda")
    seeds = torch.full((rows,), 42, dtype=torch.int64, device="cuda")
    offsets = torch.arange(rows, dtype=torch.int64, device="cuda")
    ex = vp._PairExchange(None, tp_size, rank)
    layout = ex.layout(rows, shard, local.device)
    got = local_sample_softcap(
        local, col_base, layout, temps, seeds, offsets, 1e-6, softcap=spec["softcap"]
    )
    ref = local_sample_softcap.reference(
        local, col_base, layout, temps, seeds, offsets, 1e-6, softcap=spec["softcap"]
    )
    if spec["temperature"] <= 1e-6:
        assert torch.equal(got, ref)
    else:
        capped = (
            torch.tanh(local.float() / float(spec["softcap"])) * float(spec["softcap"])
            if spec["softcap"]
            else local.float()
        ).contiguous()
        ref_layout = ex.layout(rows, shard, local.device)
        vp._local_sample_kernel[(rows, ref_layout.splits)](
            capped,
            capped.stride(0),
            shard,
            col_base,
            ref_layout.chunk,
            temps,
            seeds,
            offsets,
            1e-6,
            ref_layout.buffer,
            ref_layout.buffer.stride(0),
            ref_layout.slot0,
            ref_layout.zero_lo,
            ref_layout.zero_hi,
            ZERO_WIDTH=ref_layout.zero_width,
            BLOCK_V=vp._LOCAL_BLOCK_V,
            num_warps=8,
            enable_fp_fusion=not bool(spec["softcap"]),
        )
        assert torch.equal(got, ref_layout.buffer)


@pytest.mark.parametrize(
    "cell",
    rnn_markov_reduce_input.CELLS,
    ids=[c.why[:48] for c in rnn_markov_reduce_input.CELLS],
)
def test_rnn_markov_reduce_input_cells(cell, certifying) -> None:  # noqa: F811
    certifying(rnn_markov_reduce_input)
    spec = cell.spec
    num_reqs = spec["num_reqs"]
    block_size = spec["block_size"]
    step = spec["step"]
    from_anchor = spec["from_anchor"]
    has_state = spec["has_state"]
    build_input = spec["build_input"]
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    n_slots = 8
    vals = torch.randn(num_reqs, n_slots, device="cuda", generator=gen)
    gidx = torch.randint(0, VOCAB, (num_reqs, n_slots), device="cuda", generator=gen).to(
        torch.float32
    )
    pairs = torch.stack((vals, gidx), dim=-1).reshape(num_reqs, n_slots * 2).contiguous()
    anchor = torch.randint(0, VOCAB, (num_reqs,), dtype=torch.int64, device="cuda", generator=gen)
    if num_reqs > 1:
        anchor[-1] = -1
    emb = (torch.randn(VOCAB, RANK, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
    state = (
        (torch.randn(num_reqs, RANK, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
        if has_state
        else None
    )
    step_hidden = (torch.randn(num_reqs, HIDDEN, device="cuda", generator=gen) * 0.1).to(
        torch.bfloat16
    )
    joint_in = torch.zeros(num_reqs, 2 * RANK + HIDDEN, dtype=torch.bfloat16, device="cuda")
    tokens = torch.full((num_reqs, block_size), -1, dtype=torch.int32, device="cuda")
    ref_joint, ref_tokens = rnn_markov_reduce_input.reference(
        pairs,
        n_slots,
        anchor,
        emb,
        state,
        step_hidden,
        joint_in,
        tokens,
        step,
        from_anchor=from_anchor,
        build_input=build_input,
    )
    rnn_markov_reduce_input(
        pairs,
        n_slots,
        anchor,
        emb,
        state,
        step_hidden,
        joint_in,
        tokens,
        step,
        from_anchor=from_anchor,
        build_input=build_input,
    )
    assert torch.equal(tokens, ref_tokens)
    if build_input:
        assert torch.equal(joint_in.view(torch.int16), ref_joint.view(torch.int16))


@pytest.mark.parametrize(
    "cell",
    rnn_markov_add_local_argmax.CELLS,
    ids=[c.why[:48] for c in rnn_markov_add_local_argmax.CELLS],
)
def test_rnn_markov_add_local_argmax_cells(cell, certifying) -> None:  # noqa: F811
    certifying(rnn_markov_add_local_argmax)
    spec = cell.spec
    num_reqs, tp_size, rank = spec["num_reqs"], spec["tp_size"], spec["rank"]
    shard = spec["vocab"] // tp_size
    col_base = rank * shard
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    dtype = torch.bfloat16 if spec["softcap"] is not None else torch.float32
    step_logits = (torch.randn(num_reqs, shard, device="cuda", generator=gen) * 3.0).to(dtype)
    local_bias = (torch.randn(num_reqs, shard, device="cuda", generator=gen) * 0.5).to(
        torch.bfloat16
    )
    biased_out = (
        torch.empty(num_reqs, shard, dtype=torch.float32, device="cuda")
        if spec["store_biased"]
        else None
    )
    ex = vp._PairExchange(None, tp_size, rank)
    layout = ex.layout(num_reqs, shard, step_logits.device)
    ref_pairs, ref_biased = rnn_markov_add_local_argmax.reference(
        step_logits,
        local_bias,
        col_base,
        layout,
        softcap=spec["softcap"],
        biased_out=biased_out,
    )
    got_pairs = rnn_markov_add_local_argmax(
        step_logits,
        local_bias,
        col_base,
        layout,
        softcap=spec["softcap"],
        biased_out=biased_out,
    )
    assert torch.equal(got_pairs, ref_pairs)
    if biased_out is not None:
        assert ref_biased is not None
        assert torch.equal(biased_out, ref_biased)


def test_vp_markov_ops_guards() -> None:
    ex = vp._PairExchange(None, 4, 0)
    layout = ex.layout(2, 64, torch.device("cuda"))
    with validating(local_argmax_softcap), pytest.raises(ValueError, match="unit last stride"):
        local_argmax_softcap(torch.zeros(64, 2, dtype=torch.bfloat16, device="cuda").t(), 0, layout)
    with validating(rnn_markov_reduce_input), pytest.raises(ValueError, match="step must be > 0"):
        rnn_markov_reduce_input(
            torch.zeros(2, 4, device="cuda"),
            2,
            torch.zeros(2, dtype=torch.int64, device="cuda"),
            torch.zeros(16, 8, dtype=torch.bfloat16, device="cuda"),
            None,
            torch.zeros(2, 16, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(2, 32, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(2, 3, dtype=torch.int32, device="cuda"),
            0,
            from_anchor=False,
            build_input=True,
        )

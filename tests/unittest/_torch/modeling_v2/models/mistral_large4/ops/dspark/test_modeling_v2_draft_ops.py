# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103/SM107 GPU tests for all 7 Mistral Large 4 DSpark draft ops in `ops/dspark/draft_ops.py`."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark import draft_ops

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="requires SM103 or SM107",
)

attention = draft_ops.triton_draft_attention
latent_tail = draft_ops.triton_latent_tail
query_rope_tail = draft_ops.triton_query_rope_tail
embed_draft_block = draft_ops.triton_embed_draft_block
markov_input = draft_ops.triton_markov_input
markov_gate = draft_ops.triton_markov_gate
markov_logits = draft_ops.triton_markov_logits

LAT, PE = draft_ops.LAT, draft_ops.PE
SCALE = 192**-0.5
VOCAB = 204800
MARKOV_RANK = 512
HIDDEN = 6144
ROPE_ROWS = 65536
EPS = 1e-6


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def _randn(*shape, gen, dtype=torch.bfloat16, std=1.0):
    return (torch.randn(shape, device="cuda", generator=gen) * std).to(dtype)


def _rope_table() -> torch.Tensor:
    inv = 1.0 / 10000 ** (torch.arange(0, PE, 2, dtype=torch.float32) / PE)
    angle = torch.arange(ROPE_ROWS, dtype=torch.float32)[:, None] * inv[None, :]
    cos = angle.cos().to(torch.bfloat16).float()
    sin = angle.sin().to(torch.bfloat16).float()
    return torch.cat((cos, sin), dim=1).cuda().contiguous()


def _bitwise(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and torch.equal(a.view(torch.int16), b.view(torch.int16))


class _Context:
    def __init__(self, spec, seed: int):
        gen = _gen(seed)
        self.page = page = spec["page"]
        self.batch = batch = spec["batch"]
        self.lengths = list(spec["lengths"])
        capacity = [length + 32 for length in self.lengths]
        owned = [-(-c // page) for c in capacity]
        slots = batch + 1
        self.table = torch.zeros(slots, max(owned), dtype=torch.int32, device="cuda")
        pages = torch.randperm(sum(owned), device="cuda", generator=gen).to(torch.int32) + 1
        self.pool5 = torch.full(
            (sum(owned) + 1, 1, 1, page, LAT + PE),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        self.table_rows = torch.randperm(slots, device="cuda", generator=gen)[:batch]
        start = 0
        for b in range(batch):
            row = int(self.table_rows[b])
            self.table[row, : owned[b]] = pages[start : start + owned[b]]
            start += owned[b]
            self._write(b, 0, self.lengths[b], gen)
        self.pool = self.pool5[:, 0, 0]
        self.length_t = torch.tensor(self.lengths, dtype=torch.int64, device="cuda")

    def _write(self, b: int, first: int, last: int, gen) -> None:
        if last <= first:
            return
        row = self.table[int(self.table_rows[b])].long()
        positions = torch.arange(first, last, device="cuda")
        self.pool5[row[positions // self.page], 0, 0, positions % self.page] = _randn(
            last - first, LAT + PE, gen=gen
        )


@contextmanager
def _fp32_reduced_bf16_matmul():
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_bf16_reduced_precision_reduction
    matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous


@pytest.mark.parametrize("cell", attention.CELLS, ids=[c.why[:48] for c in attention.CELLS])
def test_draft_attention_cells(cell, certifying) -> None:  # noqa: F811
    certifying(attention)
    seed = cell.seed_base()
    ctx = _Context(cell.spec, seed)
    gen = _gen(seed + 1)
    query = _randn(ctx.batch, cell.spec["block"], cell.spec["heads"], LAT + PE, gen=gen)
    block_kv = _randn(ctx.batch, cell.spec["block"], LAT + PE, gen=gen)
    args = (
        query,
        ctx.pool,
        ctx.table,
        ctx.table_rows,
        ctx.length_t,
        block_kv,
        SCALE,
        cell.spec["window"],
    )
    out = attention(*args)
    with _fp32_reduced_bf16_matmul():
        ref = attention.reference(*args)
    assert not out.isnan().any()
    assert_within_ulp(out, ref, element_ulp=8, rms_ulp=1.5)


@pytest.mark.parametrize("cell", latent_tail.CELLS, ids=[c.why[:48] for c in latent_tail.CELLS])
def test_latent_tail_cells(cell, certifying) -> None:  # noqa: F811
    certifying(latent_tail)
    spec = cell.spec
    gen = _gen(cell.seed_base())
    rows = spec["rows"]
    kv = _randn(rows, LAT + PE, gen=gen, std=3.0)
    weight = (1 + 0.1 * torch.randn(1, LAT, device="cuda", generator=gen)).to(torch.bfloat16)
    positions = torch.randint(0, ROPE_ROWS, (rows,), device="cuda", generator=gen)
    table = _rope_table()
    if spec["with_q"]:
        heads = spec["heads"]
        q = _randn(rows, heads * (128 + PE), gen=gen)
        query = _randn(rows // 3, 3, heads, LAT + PE, gen=gen)
        buf = torch.full(
            (rows // 3, 3, LAT + PE), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        ref_buf, ref_q = buf.clone(), query.clone()
        latent_tail(kv, weight, EPS, positions, table, buf, q=q, query=query, nope=128)
        latent_tail.reference(
            kv, weight, EPS, positions, table, ref_buf, q=q, query=ref_q, nope=128
        )
        assert torch.equal(buf[..., LAT:], ref_buf[..., LAT:])
        assert_within_ulp(buf[..., :LAT], ref_buf[..., :LAT], element_ulp=2, rms_ulp=0.25)
        assert torch.equal(query[..., LAT:], ref_q[..., LAT:])
    else:
        buf = torch.full((rows, 3, 1, LAT + PE), float("nan"), dtype=torch.bfloat16, device="cuda")
        ref_buf = buf.clone()
        latent_tail(kv, weight, EPS, positions, table, buf[:, 1])
        latent_tail.reference(kv, weight, EPS, positions, table, ref_buf[:, 1])
        assert torch.cat((buf[:, :1], buf[:, 2:]), dim=1).isnan().all()
        assert torch.equal(buf[:, 1, ..., LAT:], ref_buf[:, 1, ..., LAT:])
        assert_within_ulp(
            buf[:, 1, ..., :LAT], ref_buf[:, 1, ..., :LAT], element_ulp=2, rms_ulp=0.25
        )


@pytest.mark.parametrize(
    "cell", query_rope_tail.CELLS, ids=[c.why[:48] for c in query_rope_tail.CELLS]
)
def test_query_rope_tail_cells(cell, certifying) -> None:  # noqa: F811
    certifying(query_rope_tail)
    rows, heads = cell.spec["rows"], cell.spec["heads"]
    gen = _gen(cell.seed_base())
    q = _randn(rows, heads * (128 + PE), gen=gen)
    query = _randn(rows // 3, 3, heads, LAT + PE, gen=gen)
    positions = torch.randint(0, ROPE_ROWS, (rows,), device="cuda", generator=gen)
    table = _rope_table()
    expected = query.clone()
    query_rope_tail.reference(q, positions, table, expected, nope=128)
    query_rope_tail(q, positions, table, query, nope=128)
    assert torch.equal(query, expected)


@pytest.mark.parametrize(
    "cell", embed_draft_block.CELLS, ids=[c.why[:48] for c in embed_draft_block.CELLS]
)
def test_embed_draft_block_cells(cell, certifying) -> None:  # noqa: F811
    certifying(embed_draft_block)
    batch, block = cell.spec["batch"], cell.spec["block"]
    gen = _gen(cell.seed_base())
    embed = _randn(VOCAB, HIDDEN, gen=gen)
    masks = _randn(block - 1, HIDDEN, gen=gen)
    anchors = torch.randint(0, VOCAB, (batch,), device="cuda", generator=gen, dtype=torch.int64)
    if batch > 1:
        anchors[0], anchors[-1] = -1, VOCAB
    out = embed_draft_block(anchors, embed, masks, block)
    assert torch.equal(out, embed_draft_block.reference(anchors, embed, masks, block))


@pytest.mark.parametrize("cell", markov_input.CELLS, ids=[c.why[:48] for c in markov_input.CELLS])
def test_markov_input_cells(cell, certifying) -> None:  # noqa: F811
    certifying(markov_input)
    batch, first = cell.spec["batch"], cell.spec["first"]
    gen = _gen(cell.seed_base())
    previous = torch.randint(0, VOCAB, (batch,), device="cuda", generator=gen)
    if batch > 1:
        previous[0], previous[-1] = -1, VOCAB
    embedding = _randn(VOCAB, MARKOV_RANK, gen=gen)
    state = None if first else _randn(batch, MARKOV_RANK, gen=gen)
    hidden = _randn(batch, 3, HIDDEN, gen=gen)[:, 1]
    out = markov_input(previous, embedding, state, hidden)
    assert _bitwise(out, markov_input.reference(previous, embedding, state, hidden))


@pytest.mark.parametrize("cell", markov_gate.CELLS, ids=[c.why[:48] for c in markov_gate.CELLS])
def test_markov_gate_cells(cell, certifying) -> None:  # noqa: F811
    certifying(markov_gate)
    batch, first = cell.spec["batch"], cell.spec["first"]
    gen = _gen(cell.seed_base())
    state = None if first else _randn(batch, MARKOV_RANK, gen=gen)
    joint = _randn(batch, 3 * MARKOV_RANK, gen=gen, std=4.0)
    new_state, emitted = markov_gate(joint, state)
    ref_state, ref_emitted = markov_gate.reference(joint, state)
    assert _bitwise(new_state, ref_state) and _bitwise(emitted, ref_emitted)
    bias = _randn(3 * MARKOV_RANK, gen=gen, std=0.5)
    b_state, b_emitted = markov_gate(joint, state, bias=bias)
    ref_b_state, ref_b_emitted = markov_gate.reference(joint, state, bias=bias)
    assert _bitwise(b_state, ref_b_state) and _bitwise(b_emitted, ref_b_emitted)


@pytest.mark.parametrize("cell", markov_logits.CELLS, ids=[c.why[:48] for c in markov_logits.CELLS])
def test_markov_logits_cells(cell, certifying) -> None:  # noqa: F811
    certifying(markov_logits)
    batch = cell.spec["batch"]
    gen = _gen(cell.seed_base())
    base = torch.randn(batch, 3, VOCAB, device="cuda", generator=gen) * 5
    bias = _randn(batch, VOCAB, gen=gen)
    # Tie across chunks to confirm first-index tie-breaking matches torch.argmax.
    for col in (1000, 1001, 150000):
        base[:, :, col] = 100.0
        bias[:, col] = 0
    refined, expected = torch.empty_like(base), torch.empty_like(base)
    for i in range(3):
        tokens = markov_logits(base[:, i], bias, refined[:, i])
        ref_tokens = markov_logits.reference(base[:, i], bias, expected[:, i])
        assert tokens.dtype == torch.int64 and torch.equal(tokens, ref_tokens)
        assert bool((tokens == 1000).all())
    assert torch.equal(refined, expected)

    # Fused BF16 softcap path matches standalone widen+softcap followed by markov_logits bitwise.
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.activation.triton_widen_softcap import (  # noqa: E501
        triton_widen_softcap,
    )

    base_bf16 = _randn(batch, VOCAB, gen=gen, std=8.0)
    capped = triton_widen_softcap(base_bf16, 30.0)
    ref_out = torch.empty_like(capped)
    got_out = torch.empty_like(capped)
    ref_tok = markov_logits(capped, bias, ref_out)
    got_tok = markov_logits(base_bf16, bias, got_out, softcap=30.0)
    got_tok_greedy = markov_logits(base_bf16, bias, None, softcap=30.0)
    assert torch.equal(got_out, ref_out)
    assert torch.equal(got_tok, ref_tok) and torch.equal(got_tok_greedy, ref_tok)


def test_draft_ops_guards() -> None:
    """Invalid shapes are rejected by draft-op guards."""
    batch = 4
    previous = torch.zeros(batch, dtype=torch.int64, device="cuda")
    embedding = torch.zeros(VOCAB, MARKOV_RANK, dtype=torch.bfloat16, device="cuda")
    joint = torch.zeros(batch, 3 * MARKOV_RANK, dtype=torch.bfloat16, device="cuda")
    state = torch.zeros(batch, MARKOV_RANK, dtype=torch.bfloat16, device="cuda")
    base = torch.zeros(batch, VOCAB, dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(batch, VOCAB, dtype=torch.bfloat16, device="cuda")
    with validating(markov_gate), pytest.raises(ValueError, match="power of two"):
        markov_gate(torch.zeros(batch, 9, dtype=torch.bfloat16, device="cuda"), None)
    with validating(markov_gate), pytest.raises(ValueError, match="bias"):
        markov_gate(
            joint, state, bias=torch.zeros(MARKOV_RANK, dtype=torch.bfloat16, device="cuda")
        )
    with validating(embed_draft_block), pytest.raises(ValueError, match="masks has"):
        embed_draft_block(
            previous, embedding, torch.zeros(1, MARKOV_RANK, dtype=torch.bfloat16, device="cuda"), 3
        )
    with validating(markov_logits), pytest.raises(ValueError, match="softcap"):
        markov_logits(base, bias, None, softcap=0.0)


def test_markov_logits_nan_rows_return_valid_token() -> None:
    """All-NaN and partial-NaN rows match torch.argmax and never emit the int32 sentinel."""
    base = torch.zeros(3, VOCAB, dtype=torch.float32, device="cuda")
    bias = torch.zeros(3, VOCAB, dtype=torch.bfloat16, device="cuda")
    base[0, :] = float("nan")
    base[1, 5000] = float("nan")
    base[2, 12345] = 42.0
    out = torch.empty_like(base)
    tokens = markov_logits(base, bias, out)
    ref_tokens = markov_logits.reference(base, bias, torch.empty_like(base))
    assert tokens.dtype == torch.int64
    assert torch.equal(tokens, ref_tokens)
    assert bool(((tokens >= 0) & (tokens < VOCAB)).all())
    assert tokens.tolist() == [0, 5000, 12345]


def test_draft_attention_bounds_guards_padded_slots() -> None:
    """Out-of-range table_rows and sentinel/OOB page entries are masked without faulting or reading page 0."""
    spec = dict(batch=4, heads=64, block=3, window=2048, page=64, lengths=(256, 256, 256, 256))
    ctx = _Context(spec, seed=9091)
    # Poison page 0 with NaN so attending to a clamped -1 sentinel page would immediately surface.
    ctx.pool[0].fill_(float("nan"))
    table_rows = ctx.table_rows.clone()
    table_rows[1] = -1
    table_rows[2] = ctx.table.shape[0] + 5
    # Inject sentinel -1 and OOB page indices into slot 3's page table.
    row3 = int(table_rows[3])
    ctx.table[row3, 0] = -1
    ctx.table[row3, 1] = ctx.pool.shape[0] + 3

    gen = _gen(9092)
    query = _randn(ctx.batch, spec["block"], spec["heads"], LAT + PE, gen=gen)
    block_kv = _randn(ctx.batch, spec["block"], LAT + PE, gen=gen)
    args = (
        query,
        ctx.pool,
        ctx.table,
        table_rows,
        ctx.length_t,
        block_kv,
        SCALE,
        spec["window"],
    )
    out = attention(*args)
    with _fp32_reduced_bf16_matmul():
        ref = attention.reference(*args)
    assert bool(torch.isfinite(out).all())
    assert_within_ulp(out, ref, element_ulp=8, rms_ulp=1.5)

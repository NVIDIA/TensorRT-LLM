# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import flash_attention_4 as fa4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA4 needs CUDA")
@pytest.mark.parametrize("cell", fa4.flash_attention_4.CELLS, ids=lambda cell: cell.why)
def test_flash_attention_4(cell):
    s = cell.spec
    generator = torch.Generator(device="cuda").manual_seed(37)

    def tensor(seq, heads):
        return torch.randn(
            2, seq, heads, s["dim"], dtype=s["dtype"], device="cuda", generator=generator
        )

    q, k, v = tensor(s["sq"], s["hq"]), tensor(s["sk"], s["hk"]), tensor(s["sk"], s["hk"])
    lengths = (
        None
        if s["lengths"] is None
        else torch.tensor(s["lengths"], dtype=torch.int32, device="cuda")
    )
    kwargs = dict(softmax_scale=0.09375, causal=s["causal"], seqused_k=lengths)
    op = fa4.flash_attention_4
    op.is_valid(q, k, v, **kwargs)
    out, lse = op(q, k, v, **kwargs)
    reference, reference_lse = op.reference(q, k, v, **kwargs)
    torch.testing.assert_close(out, reference, rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(lse, reference_lse, rtol=1e-3, atol=1e-3)


@pytest.mark.cpu_only
def test_missing_fa4_preserves_import_error(monkeypatch):
    cause = ImportError("missing FA4 dependency")
    monkeypatch.setattr(fa4, "_flash_attn_fwd", None)
    monkeypatch.setattr(fa4, "_flash_attn_fwd_import_error", cause)
    q = torch.zeros(1, 4, 1, 64, dtype=torch.bfloat16)
    with pytest.raises(ImportError, match="FlashAttention 4 is not available") as error:
        fa4.flash_attention_4(q, q, q, softmax_scale=0.125)
    assert error.value.__cause__ is cause


@pytest.mark.cpu_only
def test_valid_key_length_fits_kv():
    q = torch.zeros(1, 4, 1, 64, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="valid key lengths"):
        fa4.flash_attention_4.is_valid(
            q, q, q, softmax_scale=0.125, seqused_k=torch.tensor([5], dtype=torch.int32)
        )


class _FakeCudaTensor:
    """Shape-only stand-in for a CUDA tensor: the split decision reads sizes and the device."""

    is_cuda = True
    device = "cuda:0"

    def __init__(self, batch, seq, heads, dim=128):
        self._shape = (batch, seq, heads, dim)

    def size(self, dim):
        return self._shape[dim]


@pytest.fixture
def b200(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=None: SimpleNamespace(multi_processor_count=148),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "seq, heads, expected",
    [
        (1030, 37, 1024),  # 37 x 5 blocks need a second round on 148 SMs
        (520, 74, 512),
        (4620, 8, 4608),
        (520, 148, 0),  # no idle SMs for FA4 to split the tail's keys over
        (4608, 8, 0),  # no partial block
        (1290, 37, 0),  # the partial block still fits the second round
        (200, 7, 0),  # shorter than one block
    ],
)
def test_tail_split_rows(b200, seq, heads, expected):
    q = _FakeCudaTensor(1, seq, heads)
    assert fa4._tail_split_rows(q, q, False) == expected


@pytest.mark.cpu_only
def test_tail_split_rows_declines(b200, monkeypatch):
    q = _FakeCudaTensor(1, 1030, 37)
    assert fa4._tail_split_rows(q, q, False) == 1024
    assert fa4._tail_split_rows(q, q, True) == 0  # causal
    assert fa4._tail_split_rows(_FakeCudaTensor(2, 1030, 37), q, False) == 0  # batch
    assert fa4._tail_split_rows(q, _FakeCudaTensor(1, 1030, 1), False) == 0  # GQA
    assert fa4._tail_split_rows(q, _FakeCudaTensor(1, 512, 37), False) == 0  # four key tiles
    wide = _FakeCudaTensor(1, 1030, 37, dim=256)
    assert fa4._tail_split_rows(wide, wide, False) == 0  # head dimension above 128
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    assert fa4._tail_split_rows(q, q, False) == 0


@pytest.mark.cpu_only
def test_tail_split_assembles_both_calls(monkeypatch):
    calls = []

    def fake_fwd(q, k, v, *, out=None, **kwargs):
        lengths = kwargs["seqused_k"]
        calls.append((q.size(1), None if lengths is None else lengths.tolist()))
        scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * kwargs["softmax_scale"]
        result = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v.float()).to(q.dtype)
        if out is None:
            out = result
        else:
            out.copy_(result)
        return out, scores.logsumexp(-1)

    monkeypatch.setattr(fa4, "_flash_attn_fwd", fake_fwd)
    generator = torch.Generator().manual_seed(11)
    q, k, v = (torch.randn(1, 13, 2, 8, generator=generator).bfloat16() for _ in range(3))
    monkeypatch.setattr(fa4, "_tail_split_rows", lambda q, k, causal: 0)
    single, single_lse = fa4.flash_attention_4(q, k, v, softmax_scale=0.25)
    monkeypatch.setattr(fa4, "_tail_split_rows", lambda q, k, causal: 8)
    split, split_lse = fa4.flash_attention_4(q, k, v, softmax_scale=0.25)
    # The tail call passes full key lengths so that it compiles once for padded and pad-free prompts.
    assert calls == [(13, None), (8, None), (5, [13])]
    torch.testing.assert_close(split, single)
    torch.testing.assert_close(split_lse, single_lse)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA4 needs CUDA")
def test_tail_split_matches_reference():
    # A quarter of the SMs as heads and four full blocks per head: the tail call splits its keys.
    heads = torch.cuda.get_device_properties(0).multi_processor_count // 4
    generator = torch.Generator(device="cuda").manual_seed(41)
    q, k, v = (
        torch.randn(1, 1030, heads, 128, dtype=torch.bfloat16, device="cuda", generator=generator)
        for _ in range(3)
    )
    if fa4._tail_split_rows(q, k, False) != 1024:
        pytest.skip("this GPU does not take the tail split for four blocks per head plus a tail")
    lengths = torch.tensor([1019], dtype=torch.int32, device="cuda")
    kwargs = dict(softmax_scale=0.09375, seqused_k=lengths)
    op = fa4.flash_attention_4
    out, lse = op(q, k, v, **kwargs)
    reference, reference_lse = op.reference(q, k, v, **kwargs)
    torch.testing.assert_close(out, reference, rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(lse, reference_lse, rtol=1e-3, atol=1e-3)


# The SM count the ``b200`` fixture reports.
_SMS = 148


def _exact_fwd(calls):
    """A stand-in for FA4's forward whose result per head is exact, whatever shares the call.

    ``out[s, h] = q[s, h] + sum_t (t % 5 + 1) * k[t, h] + 2 * sum_t v[t, h]`` over the valid
    keys, in float64, then one rounding to the output dtype. With inputs that are small
    multiples of 1/16 every sum is exact, so a head's bits depend neither on the other heads
    of a call nor on which query rows share it.
    """

    def forward(q, k, v, *, seqused_k=None, out=None, num_splits=0, **kwargs):
        assert kwargs["causal"] is False and kwargs["return_lse"] is True
        keys = k.size(1) if seqused_k is None else int(seqused_k[0])
        calls.append(
            dict(
                rows=q.size(1),
                heads=q.size(2),
                keys=None if seqused_k is None else keys,
                num_splits=num_splits,
                out_given=out is not None,
                q=q,
                k=k,
                v=v,
            )
        )
        weights = (torch.arange(keys) % 5 + 1).double().view(keys, 1, 1)
        summed = (k[0, :keys].double() * weights).sum(0) + 2 * v[0, :keys].double().sum(0)
        result = (q.double() + summed).to(q.dtype)
        if out is None:
            out = result
        else:
            out.copy_(result)
        return out, torch.zeros(q.size(0), q.size(2), q.size(1))

    return forward


def _exact_qkv(seq, heads, dim, seed):
    generator = torch.Generator().manual_seed(seed)
    return tuple(
        (torch.randint(-128, 128, (1, seq, heads, dim), generator=generator) / 16).bfloat16()
        for _ in range(3)
    )


@pytest.mark.cpu_only
def test_last_head_apart_assembles_the_single_call(monkeypatch):
    """The last head runs as a call of its own, on head slices of the caller's tensors, with
    one key range per row; the query tail stays one call over all heads with explicit key
    lengths, as in the single call; and ``between`` sees the first heads' output before the
    last head's call is queued."""
    calls, order = [], []
    seq, heads, dim, main_rows = 13, 4, 8, 8
    monkeypatch.setattr(fa4, "_flash_attn_fwd", _exact_fwd(calls))
    monkeypatch.setattr(fa4, "_tail_split_rows", lambda q, k, causal: main_rows)
    q, k, v = _exact_qkv(seq, heads, dim, seed=7)
    single, _ = fa4.flash_attention_4(q, k, v, softmax_scale=0.25)
    calls.clear()
    seen = []

    def between(first):
        order.append(len(calls))
        seen.append(first)

    last, tail = fa4.flash_attention_4.last_head_apart(q, k, v, softmax_scale=0.25, between=between)
    described = [(c["rows"], c["heads"], c["keys"], c["num_splits"], c["out_given"]) for c in calls]
    assert described == [
        (main_rows, heads - 1, None, 1, False),
        (main_rows, 1, None, 1, True),
        # The tail call of the single call: all heads, explicit key lengths, FA4's own split.
        (seq - main_rows, heads, seq, 0, False),
    ]
    # between() ran after the first heads were queued and before the last head.
    assert order == [1] and len(seen) == 1
    first = seen[0]
    assert first.shape == (1, main_rows, heads - 1, dim) and last.shape == (1, seq, 1, dim)
    assert torch.equal(first, single[:, :main_rows, : heads - 1])
    assert torch.equal(last[:, :main_rows], single[:, :main_rows, heads - 1 :])
    assert tail.shape == (1, seq - main_rows, heads, dim)
    assert torch.equal(tail, single[:, main_rows:])
    # Q/K/V reach FA4 as head slices of the caller's memory: no copy.
    for index, (lo, hi) in enumerate(((0, heads - 1), (heads - 1, heads))):
        for name, source in (("q", q), ("k", k), ("v", v)):
            given = calls[index][name]
            assert given.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
            assert given.storage_offset() == lo * dim
            assert given.stride() == source.stride() and given.size(2) == hi - lo


def _fa4_heuristic(total_mblocks, num_sms, num_n_blocks, max_splits=128):
    """``num_splits_heuristic`` of flash-attn-4 (``flash_attn/cute/interface.py``), restated:
    the rule ``_splits_keys`` follows."""
    if num_n_blocks <= 4:
        return 1
    return min(num_sms // total_mblocks, max_splits, num_n_blocks)


@pytest.mark.cpu_only
def test_splits_keys_restates_fa4s_heuristic():
    """For every length up to 6,000 rows: FA4 takes more than one key range exactly where
    ``_splits_keys`` says so, with FA4's own block counts (256 query rows, or one block up to
    128 rows; 128 key rows)."""
    for heads in (1, 7, 14, 28):
        for seq in range(1, 6001):
            query_blocks = heads * (-(-seq // 256) if seq > 128 else 1)
            splits = _fa4_heuristic(query_blocks, _SMS, -(-seq // 128))
            assert fa4._splits_keys(heads, seq, seq, _SMS) == (splits > 1), (heads, seq)


@pytest.mark.cpu_only
def test_last_head_apart_declines_where_the_bits_would_differ(b200, monkeypatch):
    """The last head apart keeps the bits of the single call unless FA4 splits the keys of
    that call, and only an SM100 GPU is known to follow the rule restated here."""
    op = fa4.flash_attention_4
    # Seven heads of ten query blocks cover 70 of 148 SMs: FA4 takes two key ranges. One more
    # block a head covers more than half of the SMs, and four key tiles are never split.
    split = _FakeCudaTensor(1, 10 * 256, 7)
    reason = fa4._last_head_apart_changes_bits(split, split)
    assert reason.startswith("FA4 splits the keys of a call this short over idle SMs")
    # The decline of the entry gives the bits first.
    assert op.last_head_apart_decline(split, split) == reason
    for seq in (10 * 256 + 8, 4 * 128):
        kept = _FakeCudaTensor(1, seq, 7)
        assert fa4._last_head_apart_changes_bits(kept, kept) is None
    # Other architectures may lay a call out differently: never claim the same bits there.
    for capability in ((10, 3), (9, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
        for tensor in (split, _FakeCudaTensor(1, _SMS * 256, 7)):
            assert op.last_head_apart_decline(tensor, tensor) == (
                "FA4's key split is known for SM100 only"
            )
    # FA4 has no kernel for a tensor that is not on a GPU: nothing to decline.
    cpu = torch.zeros(1, 2048, 7, 8, dtype=torch.bfloat16)
    assert op.last_head_apart_decline(cpu, cpu) is None


@pytest.mark.cpu_only
def test_apart_adds_a_round_counts_both_calls():
    """For every block count up to three times the SMs: the two head groups never take fewer
    rounds than the single call, one more at most, and as many when a head's blocks are a
    multiple of the SMs."""
    heads = 7

    def rounds(blocks):
        return -(-blocks // _SMS)

    for blocks in range(1, 3 * _SMS + 1):
        apart = rounds((heads - 1) * blocks) + rounds(blocks)
        single = rounds(heads * blocks)
        assert apart - single in (0, 1), blocks
        for rows in (256 * blocks, 256 * blocks - 255):
            assert fa4._apart_adds_a_round(heads, rows, _SMS) == (apart > single), rows
        if blocks % _SMS == 0:
            assert not fa4._apart_adds_a_round(heads, 256 * blocks, _SMS)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "seq, heads, declines",
    [
        # One block per SM for every head in front of the tail split: 6 + 1 rounds against 7.
        (_SMS * 256 + 24, 7, False),
        # 21 blocks a head in front of the tail split: 1 + 1 rounds against 1.
        (21 * 256 + 24, 7, True),
    ],
    ids=["one_block_per_sm", "less_than_one_round"],
)
def test_last_head_apart_declines_where_it_would_add_a_round(b200, seq, heads, declines):
    q = _FakeCudaTensor(1, seq, heads)
    op = fa4.flash_attention_4
    assert fa4._last_head_apart_changes_bits(q, q) is None
    # Both lengths take the tail split, and the rounds are counted over the rows in front of
    # it: counted over all rows, both verdicts would be the other way round.
    assert fa4._tail_split_rows(q, q, False) == seq - 24
    reason = op.last_head_apart_decline(q, q)
    assert (reason is not None) == declines
    if declines:
        # A sentence part without the shapes: the caller reports it once.
        assert reason == (
            "at this length the last head attended apart would take one more FA4 round than "
            "the call over all heads"
        )

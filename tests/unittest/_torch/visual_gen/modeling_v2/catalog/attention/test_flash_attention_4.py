# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import importlib.metadata
import importlib.util
import inspect
import os
import sys
import threading
import types
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch import cute_dsl_utils
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import flash_attention_4 as fa4
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    fa4 as h3_fa4,
)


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

    def __init__(self, batch: int, seq: int, heads: int, dim: int = 128) -> None:
        self._shape = (batch, seq, heads, dim)

    def size(self, dim: int) -> int:
        return self._shape[dim]


@pytest.fixture
def b200(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fa4, "_fa4_2cta_forward_enabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=None: types.SimpleNamespace(multi_processor_count=148),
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
def test_tail_split_rows(b200: None, seq: int, heads: int, expected: int) -> None:
    q = _FakeCudaTensor(1, seq, heads)
    assert fa4._tail_split_rows(q, q, q, False) == expected


@pytest.mark.cpu_only
def test_tail_split_rows_declines(b200: None, monkeypatch: pytest.MonkeyPatch) -> None:
    q = _FakeCudaTensor(1, 1030, 37)
    assert fa4._tail_split_rows(q, q, q, False) == 1024
    assert fa4._tail_split_rows(q, q, q, True) == 0  # causal
    assert fa4._tail_split_rows(_FakeCudaTensor(2, 1030, 37), q, q, False) == 0  # batch
    assert fa4._tail_split_rows(q, _FakeCudaTensor(1, 1030, 1), q, False) == 0  # GQA
    assert fa4._tail_split_rows(q, _FakeCudaTensor(1, 512, 37), q, False) == 0  # four key tiles
    wide = _FakeCudaTensor(1, 1030, 37, dim=256)
    assert fa4._tail_split_rows(wide, wide, wide, False) == 0  # head dimension above 128
    narrow = _FakeCudaTensor(1, 1030, 37, dim=64)
    assert fa4._tail_split_rows(q, q, narrow, False) == 0  # another value head dimension
    with monkeypatch.context() as patch:
        patch.setattr(fa4, "_fa4_2cta_forward_enabled", lambda: True)
        assert fa4._tail_split_rows(q, q, q, False) == 0  # FA4's 2-CTA forward
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 3))
    assert fa4._tail_split_rows(q, q, q, False) == 1024
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 1))
    assert fa4._tail_split_rows(q, q, q, False) == 0


@pytest.mark.cpu_only
def test_tail_split_assembles_both_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        seqused_k: torch.Tensor | None,
        softmax_scale: float,
        num_splits: int,
        out: torch.Tensor | None = None,
        **_kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((q.size(1), None if seqused_k is None else seqused_k.tolist(), num_splits))
        scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * softmax_scale
        result = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v.float()).to(q.dtype)
        if out is None:
            out = result
        else:
            out.copy_(result)
        return out, scores.logsumexp(-1)

    monkeypatch.setattr(fa4, "_flash_attn_fwd", fake_fwd)
    generator = torch.Generator().manual_seed(11)
    q, k, v = (torch.randn(1, rows, 2, 8, generator=generator).bfloat16() for rows in (13, 17, 17))
    monkeypatch.setattr(fa4, "_tail_split_rows", lambda q, k, v, causal: 0)
    single, single_lse = fa4.flash_attention_4(q, k, v, softmax_scale=0.25)
    monkeypatch.setattr(fa4, "_tail_split_rows", lambda q, k, v, causal: 8)
    split, split_lse = fa4.flash_attention_4(q, k, v, softmax_scale=0.25)
    # Query rows, key lengths, key-split count: only the tail passes lengths and requests ranges.
    assert calls == [(13, None, 0), (8, None, 0), (5, [17], 16)]
    torch.testing.assert_close(split, single)
    torch.testing.assert_close(split_lse, single_lse)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA4 needs CUDA")
@pytest.mark.parametrize(
    "rows, valid_keys",
    [
        (1030, 1019),  # padded keys, a tail of up to 128 rows
        (1200, None),  # no key lengths, a longer tail
    ],
)
def test_tail_split_matches_reference(rows: int, valid_keys: int | None) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    if fa4._fa4_2cta_forward_enabled() or capability not in fa4._FA4_ONE_CTA_MODEL_CAPABILITIES:
        pytest.skip("the tail split applies to FA4's one-CTA forward on SM100 and SM103")
    # A quarter of the SMs as heads and four full blocks per head: the tail call splits its keys.
    heads = torch.cuda.get_device_properties(device).multi_processor_count // 4
    generator = torch.Generator(device=device).manual_seed(41)
    q, k, v = (
        torch.randn(1, rows, heads, 128, dtype=torch.bfloat16, device=device, generator=generator)
        for _ in range(3)
    )
    assert fa4._tail_split_rows(q, k, v, False) == 1024
    lengths = (
        None if valid_keys is None else torch.tensor([valid_keys], dtype=torch.int32, device=device)
    )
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
                scale=kwargs["softmax_scale"],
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
    monkeypatch.setattr(fa4, "_tail_split_rows", lambda q, k, v, causal: main_rows)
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
        # The tail call of the single call: all heads, explicit key lengths and key ranges.
        (seq - main_rows, heads, seq, 16, False),
    ]
    # The stand-in's result does not depend on the scale, so each call's scale is checked here.
    assert [c["scale"] for c in calls] == [0.25] * 3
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


@pytest.mark.cpu_only
def test_last_head_apart_declines_where_the_bits_would_differ(b200, monkeypatch):
    """The last head apart keeps the bits of the single call unless FA4 splits the keys of
    that call, and only SM100 and SM103 GPUs under the one-CTA forward are known to follow the
    rule restated here."""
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
    # SM103 runs the same one-CTA forward and follows the same rule.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 3))
    assert fa4._last_head_apart_changes_bits(split, split) == reason
    # Other architectures may lay a call out differently: never claim the same bits there.
    for capability in ((10, 7), (9, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
        for tensor in (split, _FakeCudaTensor(1, _SMS * 256, 7)):
            assert op.last_head_apart_decline(tensor, tensor) == (
                "FA4's key split is known for SM100 and SM103 only"
            )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    # The 2-CTA forward owns other query rows per CTA.
    monkeypatch.setattr(fa4, "_fa4_2cta_forward_enabled", lambda: True)
    assert op.last_head_apart_decline(split, split) == fa4._TWO_CTA_DECLINE
    assert "FA_DISABLE_2CTA=0" in fa4._TWO_CTA_DECLINE
    # FA4 has no kernel for a tensor that is not on a GPU: nothing to decline.
    cpu = torch.zeros(1, 2048, 7, 8, dtype=torch.bfloat16)
    assert op.last_head_apart_decline(cpu, cpu) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "heads, blocks, adds",
    [
        (7, 21, True),  # 147 blocks fit one round; apart, 126 and 21 blocks take a round each
        (7, 22, False),  # 154 blocks take two rounds; apart, 132 and 22 blocks take one each
        (7, 74, False),  # 518 blocks take 4 rounds; apart, 444 take exactly 3 and 74 take 1
        (7, 148, False),  # one block per SM for every head: 6 + 1 rounds against 7
        (7, 149, True),  # 1043 blocks take 8 rounds; apart, 894 take 7 and 149 take 2
        (28, 6, True),  # 168 blocks take 2 rounds; apart, 162 take 2 and 6 take 1
        (28, 16, False),  # 448 blocks take 4 rounds; apart, 432 take 3 and 16 take 1
        (2, 74, True),  # 148 blocks fill one round; apart, 74 and 74 take a round each
        (2, 75, False),  # 150 blocks take 2 rounds; apart, 75 and 75 take one each
    ],
)
def test_apart_adds_a_round_counts_both_calls(heads: int, blocks: int, adds: bool) -> None:
    """The rounds of the two head groups against those of the single call, on 148 SMs. A
    partial last block of query rows counts as a block."""
    for rows in (256 * blocks, 256 * blocks - 255):
        assert fa4._apart_adds_a_round(heads, rows, _SMS) == adds, rows


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "seq, heads, declines",
    [
        # One block per SM for every head in front of the tail split: 6 + 1 rounds against 7.
        (_SMS * 256 + 40, 7, False),
        # 21 blocks a head in front of the tail split: 1 + 1 rounds against 1.
        (21 * 256 + 40, 7, True),
    ],
    ids=["one_block_per_sm", "less_than_one_round"],
)
def test_last_head_apart_declines_where_it_would_add_a_round(b200, seq, heads, declines):
    q = _FakeCudaTensor(1, seq, heads)
    op = fa4.flash_attention_4
    assert fa4._last_head_apart_changes_bits(q, q) is None
    # Both lengths take the tail split, and the rounds are counted over the rows in front of
    # it: counted over all rows, both verdicts would be the other way round.
    assert fa4._tail_split_rows(q, q, q, False) == seq - 40
    reason = op.last_head_apart_decline(q, q)
    assert (reason is not None) == declines
    if declines:
        # A sentence part without the shapes: the caller reports it once.
        assert reason == (
            "at this length the last head attended apart would take one more FA4 round than "
            "the call over all heads"
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", fa4._FA4_ONE_CTA_MODEL_CAPABILITIES, ids=["sm100", "sm103"])
@pytest.mark.parametrize(
    "shape", [(1, 0, 7), (1, 1030, 0), (0, 1030, 7)], ids=["rows", "heads", "batch"]
)
def test_last_head_apart_declines_an_empty_call(b200, monkeypatch, capability, shape):
    """A call with nothing to attend keeps the single call; the key-split count divides by its blocks."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    q = _FakeCudaTensor(*shape)
    k = _FakeCudaTensor(1, 4 * 128 + 1, 7)
    assert fa4.flash_attention_4.last_head_apart_decline(q, k) == (
        "a call with no query rows or no heads has no last head to attend apart"
    )


@pytest.mark.cpu_only
def test_last_head_apart_declines_with_the_2cta_forward(
    b200: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rounds are counted for FA4's one-CTA forward. With the 2-CTA forward enabled a call
    keeps the single call, also one that the one-CTA count admits."""
    op = fa4.flash_attention_4
    # 14 heads of 11 query blocks: 154 blocks take two rounds on 148 SMs, and so do the 143
    # and the 11 blocks of the two head groups. No tail split, and no key split.
    q = _FakeCudaTensor(1, 11 * 256, 14)
    assert op.last_head_apart_decline(q, q) is None
    monkeypatch.setattr(fa4, "_fa4_2cta_forward_enabled", lambda: True)
    assert op.last_head_apart_decline(q, q) == fa4._TWO_CTA_DECLINE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA4 needs CUDA")
@pytest.mark.parametrize("heads", [7, 14, 28], ids=lambda heads: f"{heads}heads")
def test_last_head_apart_matches_the_single_call_on_fa4(heads: int) -> None:
    """FA4 itself: the two head groups and the query tail, put together, are the bits of the
    call over all heads, for the heads a rank attends when 8, 4 or 2 ranks share 56."""
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    if fa4._fa4_2cta_forward_enabled() or capability not in fa4._FA4_ONE_CTA_MODEL_CAPABILITIES:
        pytest.skip(
            "the last head apart keeps the bits with FA4's one-CTA forward on SM100 and SM103"
        )
    op = fa4.flash_attention_4
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    block = fa4._FA4_SM100_QUERY_ROWS_PER_CTA

    def accepted(rows: int) -> bool:
        # The shape the rule reads, without its memory.
        shape = torch.empty(1, 1, 1, 128, dtype=torch.bfloat16, device=device)
        shape = shape.expand(1, rows, heads, 128)
        return op.last_head_apart_decline(shape, shape) is None

    # The shortest accepted length: the last head alone leaves SMs idle there, so FA4 would
    # split its keys if the call did not forbid it. Then one query block per SM for every
    # head, just below the boundary (no tail split) and just above it (tail split).
    short = next(rows for rows in range(block, sms * block, block) if accepted(rows))
    assert fa4._splits_keys(1, short, short, sms)
    generator = torch.Generator(device=device).manual_seed(43)
    for seq in (short, sms * block - 16, sms * block + 8):
        q, k, v = (
            torch.randn(
                1, seq, heads, 128, dtype=torch.bfloat16, device=device, generator=generator
            )
            for _ in range(3)
        )
        assert op.last_head_apart_decline(q, k) is None
        main = fa4._tail_split_rows(q, k, v, False) or seq
        padded = torch.tensor([seq - 3], dtype=torch.int32, device=device)
        for lengths in (None, padded):
            single, _ = op(q, k, v, softmax_scale=0.09375, seqused_k=lengths)
            groups: list[torch.Tensor] = []
            last, tail = op.last_head_apart(
                q, k, v, softmax_scale=0.09375, between=groups.append, seqused_k=lengths
            )
            (first,) = groups
            assert (tail is None) == (main == seq)
            apart = torch.cat((first, last[:, :main]), dim=2)
            if tail is not None:
                apart = torch.cat((apart, tail), dim=1)
            torch.testing.assert_close(apart, single, rtol=0, atol=0)


def _fake_fa4_utils(monkeypatch, disabled, cuda12_veto=False, hooks=True, version="4.0.0b19"):
    """A stand-in for flash_attn.cute.utils shaped like FA4 4.0.0b19's 2-CTA policy."""
    utils = types.ModuleType("flash_attn.cute.utils")
    utils._fa_disable_2cta_enabled = disabled
    utils._fa_disable_2cta_cuda12 = cuda12_veto
    if hooks:

        def _get_disable_2cta_default(is_fwd=False):
            if is_fwd:
                return utils._fa_disable_2cta_enabled or utils._fa_disable_2cta_cuda12
            return utils._fa_disable_2cta_enabled

        utils._get_disable_2cta_default = _get_disable_2cta_default
    cute = types.ModuleType("flash_attn.cute")
    cute.utils = utils
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))
    monkeypatch.setitem(sys.modules, "flash_attn.cute", cute)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.utils", utils)
    monkeypatch.setattr(fa4.importlib.metadata, "version", lambda name: version)
    monkeypatch.setattr(fa4, "_fa4_hook_state", [])
    return utils


def _policy(monkeypatch, operator, fa4_loaded=True) -> None:
    if operator is None:
        monkeypatch.delenv("FA_DISABLE_2CTA", raising=False)
    else:
        monkeypatch.setenv("FA_DISABLE_2CTA", operator)
    monkeypatch.setattr(fa4, "_flash_attn_fwd", object() if fa4_loaded else None)


def _policy_seen(two_cta: bool) -> bool:
    with fa4._fa4_forward_policy(two_cta):
        return fa4._fa4_2cta_forward_enabled()


@pytest.mark.cpu_only
def test_two_cta_call_lifts_trtllm_default_for_itself_only(monkeypatch):
    utils = _fake_fa4_utils(monkeypatch, disabled=True)
    _policy(monkeypatch, operator=None)
    assert _policy_seen(two_cta=True) is True
    # FA4's own flag is never written; after the block every caller sees the process default.
    assert utils._fa_disable_2cta_enabled is True
    assert utils._get_disable_2cta_default(is_fwd=True) is True
    assert _policy_seen(two_cta=False) is False


@pytest.mark.cpu_only
def test_two_cta_call_leaves_backward_default(monkeypatch):
    utils = _fake_fa4_utils(monkeypatch, disabled=True)
    _policy(monkeypatch, operator=None)
    with fa4._fa4_forward_policy(True):
        assert utils._get_disable_2cta_default(is_fwd=False) is True


@pytest.mark.cpu_only
def test_two_cta_call_restores_policy_on_error(monkeypatch):
    utils = _fake_fa4_utils(monkeypatch, disabled=True)
    _policy(monkeypatch, operator=None)
    with pytest.raises(RuntimeError):
        with fa4._fa4_forward_policy(True):
            raise RuntimeError("launch failed")
    assert utils._get_disable_2cta_default(is_fwd=True) is True


@pytest.mark.cpu_only
def test_two_cta_call_keeps_operator_off(monkeypatch):
    utils = _fake_fa4_utils(monkeypatch, disabled=True)
    _policy(monkeypatch, operator="1")
    assert _policy_seen(two_cta=True) is False
    assert utils._fa_disable_2cta_enabled is True


@pytest.mark.cpu_only
@pytest.mark.parametrize("two_cta", [False, True])
def test_operator_on_applies_to_every_call(monkeypatch, two_cta):
    utils = _fake_fa4_utils(monkeypatch, disabled=False)
    _policy(monkeypatch, operator="0")
    assert _policy_seen(two_cta) is True
    assert utils._fa_disable_2cta_enabled is False


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "fake, operator, fa4_loaded",
    [
        (dict(disabled=True, cuda12_veto=True), None, True),
        (dict(disabled=True), None, False),
        (dict(disabled=True, hooks=False), None, True),
        (dict(disabled=True, version="4.0.0b20"), None, True),
    ],
    ids=["cuda12-veto", "fa4-missing", "hooks-missing", "unverified-version"],
)
def test_two_cta_call_stays_off(monkeypatch, fake, operator, fa4_loaded):
    _fake_fa4_utils(monkeypatch, **fake)
    _policy(monkeypatch, operator=operator, fa4_loaded=fa4_loaded)
    assert _policy_seen(two_cta=True) is False


@pytest.mark.cpu_only
@pytest.mark.parametrize(("disabled", "enabled"), [(True, False), (False, True), (None, True)])
@pytest.mark.parametrize("operator", [None, "1", "0"])
def test_fa4_without_the_getter_uses_the_policy_it_kept_at_import(
    monkeypatch, operator, disabled, enabled
):
    # The environment now may differ from the one FA4 was imported under; only FA4's flag counts.
    utils = _fake_fa4_utils(monkeypatch, disabled=disabled, hooks=False)
    if disabled is None:
        del utils._fa_disable_2cta_enabled
    _policy(monkeypatch, operator=operator)
    assert fa4._fa4_2cta_forward_enabled() is enabled


@pytest.mark.cpu_only
def test_nested_default_call_inside_a_two_cta_call_sees_the_default(monkeypatch):
    _fake_fa4_utils(monkeypatch, disabled=True)
    _policy(monkeypatch, operator=None)
    with fa4._fa4_forward_policy(True):
        assert fa4._fa4_2cta_forward_enabled() is True
        with fa4._fa4_forward_policy(False):
            assert fa4._fa4_2cta_forward_enabled() is False
            with fa4._fa4_forward_policy(True):
                assert fa4._fa4_2cta_forward_enabled() is True
            assert fa4._fa4_2cta_forward_enabled() is False
        assert fa4._fa4_2cta_forward_enabled() is True
    assert fa4._fa4_2cta_forward_enabled() is False


@pytest.mark.cpu_only
def test_last_head_apart_runs_the_callers_work_at_the_default(monkeypatch):
    """``between`` is the caller's work: it sees the process default, the two FA4 calls the 2-CTA scope."""
    _fake_fa4_utils(monkeypatch, disabled=True)
    _policy(monkeypatch, operator=None)
    seen = []

    def fake_call(q, k, v, scale, causal, seqused_k, out=None, num_splits=0):
        seen.append(("fa4", fa4._fa4_2cta_forward_enabled()))
        if out is None:
            out = q.new_empty(q.size(0), q.size(1), q.size(2), v.size(3))
        return out, None

    monkeypatch.setattr(fa4, "_call_fa4", fake_call)
    q = torch.zeros(1, 100, 4, 8)
    fa4._run_fa4_last_head_apart(
        q,
        q,
        q,
        1.0,
        None,
        lambda out: seen.append(("between", fa4._fa4_2cta_forward_enabled())),
        two_cta=True,
    )
    assert seen == [("fa4", True), ("between", False), ("fa4", True)]


@pytest.mark.cpu_only
def test_public_forward_runs_fa4_under_the_callers_two_cta(monkeypatch):
    """``flash_attention_4(..., two_cta=)`` reaches the policy its FA4 calls run under."""
    _fake_fa4_utils(monkeypatch, disabled=True)
    _policy(monkeypatch, operator=None)
    seen = []

    def fake_calls(q, k, v, softmax_scale, causal, seqused_k):
        seen.append(fa4._fa4_2cta_forward_enabled())
        return q, None

    monkeypatch.setattr(fa4, "_run_fa4_calls", fake_calls)
    q = torch.zeros(1, 4, 2, 8, dtype=torch.bfloat16)
    fa4.flash_attention_4(q, q, q, softmax_scale=1.0, two_cta=True)
    fa4.flash_attention_4(q, q, q, softmax_scale=1.0)
    assert seen == [True, False]


@pytest.mark.cpu_only
def test_two_cta_hook_installs_once(monkeypatch):
    utils = _fake_fa4_utils(monkeypatch, disabled=True)
    _policy(monkeypatch, operator=None)
    _policy_seen(two_cta=True)
    hook = utils._get_disable_2cta_default
    _policy_seen(two_cta=True)
    assert utils._get_disable_2cta_default is hook


def _unrelated_reader_during_override(get_default):
    """FA4's forward default as a thread that never entered the policy reads it while one H3 call holds it."""
    inside, done, seen = threading.Event(), threading.Event(), []

    def other_caller():
        if inside.wait(timeout=30):
            seen.append(get_default(is_fwd=True))
        done.set()

    thread = threading.Thread(target=other_caller)
    thread.start()
    try:
        with fa4._fa4_forward_policy(True):
            assert get_default(is_fwd=True) is False
            inside.set()
            assert done.wait(timeout=5)  # not blocked: the override is per thread, no lock is held
    finally:
        inside.set()
        thread.join(timeout=30)
    assert not thread.is_alive()
    return seen


@pytest.mark.cpu_only
def test_two_cta_call_leaves_a_concurrent_unrelated_caller_alone(monkeypatch):
    """A thread reading FA4's getter directly (any other FA4 user) sees the process default."""
    utils = _fake_fa4_utils(monkeypatch, disabled=True)
    _policy(monkeypatch, operator=None)
    fa4._install_fa4_2cta_hook()
    assert _unrelated_reader_during_override(
        lambda **kw: utils._get_disable_2cta_default(**kw)
    ) == [True]


@pytest.mark.cpu_only
def test_two_cta_scope_on_installed_fa4_reaches_its_forward_and_no_other_caller(monkeypatch):
    """On the installed FA4, the getter its forward reads is wrapped and scoped to the H3 thread."""
    # The pinned FA4 must be one the hook wraps; otherwise SM 107 loses the 2-CTA forward.
    assert importlib.metadata.version("flash-attn-4") in fa4._FA4_2CTA_HOOK_VERSIONS
    fa_utils = importlib.import_module("flash_attn.cute.utils")
    interface = importlib.import_module("flash_attn.cute.interface")
    monkeypatch.setattr(fa_utils, "_get_disable_2cta_default", fa_utils._get_disable_2cta_default)
    monkeypatch.setattr(fa_utils, "_fa_disable_2cta_enabled", True)
    monkeypatch.setattr(fa_utils, "_fa_disable_2cta_cuda12", False)
    monkeypatch.setattr(fa4, "_fa4_hook_state", [])
    _policy(monkeypatch, operator=None)
    # _flash_attn_fwd reads the getter through this module attribute on every forward.
    assert interface.utils is fa_utils
    seen = _unrelated_reader_during_override(
        lambda **kw: interface.utils._get_disable_2cta_default(**kw)
    )
    assert seen == [True]
    assert fa_utils._fa_disable_2cta_enabled is True
    assert fa_utils._get_disable_2cta_default(is_fwd=True) is True


@pytest.mark.cpu_only
def test_installed_fa4_getter_is_wrapped_when_the_catalog_is_imported():
    """Whether FA4's getter is wrapped is decided at import, not by the first two_cta call."""
    if fa4._flash_attn_fwd is None:
        pytest.skip(f"FA4 did not load: {fa4._flash_attn_fwd_import_error}")
    fa_utils = importlib.import_module("flash_attn.cute.utils")
    assert fa4._fa4_hook_state == [True]
    assert fa_utils._get_disable_2cta_default.__qualname__.startswith("_install_fa4_2cta_hook")


@pytest.mark.cpu_only
def test_fa4_policy_is_one_cta_when_fa4_did_not_load(monkeypatch, tmp_path):
    """A catalog whose FA4 import failed answers one-CTA and does not import FA4 again."""
    (tmp_path / "utils.py").write_text("raise AttributeError('a broken FA4 install')\n")
    cute = types.ModuleType("flash_attn.cute")
    cute.__path__ = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))
    monkeypatch.setitem(sys.modules, "flash_attn.cute", cute)
    monkeypatch.delitem(sys.modules, "flash_attn.cute.utils", raising=False)
    monkeypatch.setattr(fa4, "_flash_attn_fwd", None)
    assert fa4._fa4_2cta_forward_enabled() is False


@pytest.mark.cpu_only
def test_unwrapped_fa4_warning_names_the_setting_fa4_read(monkeypatch):
    """An FA4 the hook does not wrap: the warning says two_cta has no effect and FA4's own
    import-time setting stays, also for FA_DISABLE_2CTA=0 and without package metadata."""
    _fake_fa4_utils(monkeypatch, disabled=False, version=None)
    _policy(monkeypatch, operator="0")
    with patch.object(fa4.logger, "warning") as warned:
        assert fa4._two_cta_lift_available() is False
    ((message,), _) = warned.call_args
    assert "(no package metadata)" in message
    assert "two_cta=True has no effect" in message and "FA_DISABLE_2CTA" in message
    assert "stays off" not in message


def _fa4_with_utils_source(monkeypatch, tmp_path, source, version):
    """A loaded FA4 forward whose private ``flash_attn.cute.utils`` runs ``source`` when imported."""
    (tmp_path / "utils.py").write_text(source)
    cute = types.ModuleType("flash_attn.cute")
    cute.__path__ = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))
    monkeypatch.setitem(sys.modules, "flash_attn.cute", cute)
    monkeypatch.delitem(sys.modules, "flash_attn.cute.utils", raising=False)
    monkeypatch.setattr(fa4.importlib.metadata, "version", lambda name: version)
    monkeypatch.setattr(fa4, "_fa4_hook_state", [])
    _policy(monkeypatch, operator=None)


@pytest.mark.cpu_only
def test_unlisted_fa4_hook_does_not_import_fa4_private_utils(monkeypatch, tmp_path):
    """An FA4 outside the hook's list keeps its forward; its private module is never imported."""
    _fa4_with_utils_source(
        monkeypatch, tmp_path, "raise RuntimeError('private utils imported')\n", "4.0.0b20"
    )
    with patch.object(fa4.logger, "warning") as warned:
        assert fa4._install_fa4_2cta_hook() is False
    ((message,), _) = warned.call_args
    assert "4.0.0b20 is not one of" in message and "two_cta=True has no effect" in message


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "source, missing",
    [
        ("raise ImportError('no private utils')\n", "no private utils"),
        ("_fa_disable_2cta_enabled = True\n", "_get_disable_2cta_default is missing"),
    ],
    ids=["utils-import-fails", "getter-missing"],
)
def test_listed_fa4_whose_getter_cannot_be_wrapped_keeps_its_forward(
    monkeypatch, tmp_path, source, missing
):
    """A listed FA4 whose getter is not there: no error, a warning that names the getter, not the version."""
    _fa4_with_utils_source(monkeypatch, tmp_path, source, "4.0.0b19")
    with patch.object(fa4.logger, "warning") as warned:
        assert fa4._install_fa4_2cta_hook() is False
        assert fa4._two_cta_lift_available() is False
    ((message,), _) = warned.call_args
    assert "could not be wrapped" in message and missing in message
    assert "is not one of" not in message


@pytest.mark.cpu_only
def test_loaded_fa4_whose_policy_cannot_be_read_keeps_one_call(monkeypatch, tmp_path):
    """FA4 loaded, its private module unreadable: one-CTA is not confirmed, so the one-CTA rules decline."""
    _fa4_with_utils_source(
        monkeypatch, tmp_path, "raise ImportError('no private utils')\n", "4.0.0b20"
    )
    assert fa4._fa4_2cta_forward_enabled() is True
    assert "may use its 2-CTA kernels" in fa4._TWO_CTA_DECLINE


def _gpus(monkeypatch, capabilities, current=0):
    """A host whose GPU ``i`` has ``capabilities[i]``; returns the devices each capability query named."""
    queried = []

    def capability(device=None):
        index = torch.device(device).index if device is not None else None
        index = current if index is None else index
        queried.append(index)
        return capabilities[index]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    return queried


class _FakeDeviceTensor:
    """A BF16 CUDA tensor on one GPU, for the adapter's per-device request."""

    is_cuda = True
    dtype = torch.bfloat16

    def __init__(self, index: int) -> None:
        self.device = torch.device("cuda", index)

    def to(self, dtype: torch.dtype) -> "_FakeDeviceTensor":
        return self


def _calls_ask_for(monkeypatch, adapter, q, expected):
    """All three FA4 entry points of ``adapter`` pass ``two_cta=expected`` for input ``q``."""
    op = Mock()
    monkeypatch.setattr(fa4, "flash_attention_4", op)
    between = Mock()
    op.return_value = (q, None)
    adapter.forward(q, q, q)
    adapter.forward_last_head_apart(q, q, q, between=between)
    adapter.last_head_apart_decline(q, q)
    op.assert_called_once_with(
        q, q, q, softmax_scale=adapter.scale, seqused_k=None, two_cta=expected
    )
    op.last_head_apart.assert_called_once_with(
        q, q, q, softmax_scale=adapter.scale, between=between, seqused_k=None, two_cta=expected
    )
    op.last_head_apart_decline.assert_called_once_with(q, q, two_cta=expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "device, index, expected",
    [
        ("cuda:1", 1, True),
        ("cuda:0", 0, False),
        ("cuda", 1, True),
        (None, 1, True),
        ("cpu", None, False),
    ],
)
def test_h3_fa4_resolves_2cta_for_its_configured_device_at_build(
    monkeypatch, device, index, expected
):
    """GPU 0 is SM100, GPU 1 SM107 and current: calls on the configured device never query the GPU."""
    queried = _gpus(monkeypatch, {0: (10, 0), 1: (10, 7)}, current=1)
    monkeypatch.setattr(fa4.flash_attention_4, "two_cta_forward_available", lambda: True)
    config = None if device is None else types.SimpleNamespace(device=device)
    adapter = h3_fa4.H3FA4Attention.build(
        config, num_heads=2, head_dim=64, layer_idx=0, module_name="attention"
    )
    at_build = list(queried)
    q = (
        torch.zeros(1, 2, 2, 64, dtype=torch.bfloat16)
        if index is None
        else _FakeDeviceTensor(index)
    )
    for _ in range(2):
        _calls_ask_for(monkeypatch, adapter, q, expected)
    assert queried == at_build


@pytest.mark.cpu_only
@pytest.mark.parametrize("built", [True, False], ids=["build", "direct"])
def test_h3_fa4_asks_for_2cta_on_the_device_of_each_input(monkeypatch, built):
    """One adapter fed SM100, SM107 and CPU inputs: each input's device decides, resolved once each."""
    queried = _gpus(monkeypatch, {0: (10, 0), 1: (10, 7)})
    monkeypatch.setattr(fa4.flash_attention_4, "two_cta_forward_available", lambda: True)
    if built:
        adapter = h3_fa4.H3FA4Attention.build(
            None, num_heads=2, head_dim=64, layer_idx=0, module_name="attention"
        )
    else:
        adapter = h3_fa4.H3FA4Attention(num_heads=2, head_dim=64)
    cpu = torch.zeros(1, 2, 2, 64, dtype=torch.bfloat16)
    for _ in range(2):
        for q, expected in (
            (_FakeDeviceTensor(0), False),
            (_FakeDeviceTensor(1), True),
            (cpu, False),
        ):
            _calls_ask_for(monkeypatch, adapter, q, expected)
    assert sorted(queried) == [0, 1]


@pytest.mark.cpu_only
@pytest.mark.parametrize("available", [True, False])
def test_h3_fa4_says_at_load_whether_fa4_can_lift_2cta(monkeypatch, available):
    """On SM107 the adapter still asks for 2-CTA, and warns once when the installed FA4 cannot lift it."""
    _gpus(monkeypatch, {0: (10, 7)})
    monkeypatch.setattr(fa4.flash_attention_4, "two_cta_forward_available", lambda: available)
    log = Mock()
    monkeypatch.setattr(h3_fa4, "logger", log)
    adapter = h3_fa4.H3FA4Attention.build(
        None, num_heads=2, head_dim=64, layer_idx=0, module_name="attention"
    )
    assert adapter._two_cta(_FakeDeviceTensor(0)) is True
    said, silent = (
        (log.info_once, log.warning_once) if available else (log.warning_once, log.info_once)
    )
    said.assert_called_once()
    silent.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "operator, fa4_loaded, hooks, expected",
    [
        (None, True, True, True),
        ("1", True, True, False),
        (None, False, True, False),
        (None, True, False, False),
    ],
    ids=["available", "operator-off", "fa4-missing", "unknown-fa4"],
)
def test_two_cta_forward_available(monkeypatch, operator, fa4_loaded, hooks, expected):
    _fake_fa4_utils(monkeypatch, disabled=True, hooks=hooks)
    _policy(monkeypatch, operator=operator, fa4_loaded=fa4_loaded)
    assert fa4.flash_attention_4.two_cta_forward_available() is expected


class _KeysLooked:
    """FA4's forward compile cache, recording every key a call looks up, cache hits included."""

    def __init__(self, cache) -> None:
        self._cache = cache
        self.keys: list = []

    def __contains__(self, key) -> bool:
        self.keys.append(key)
        return key in self._cache

    def __getitem__(self, key):
        self.keys.append(key)
        return self._cache[key]

    def get(self, key, default=None):
        self.keys.append(key)
        return self._cache.get(key, default)

    def __setitem__(self, key, value) -> None:
        self.keys.append(key)
        self._cache[key] = value

    def __getattr__(self, name):
        return getattr(self._cache, name)


def _two_cta_key_index(interface) -> int | None:
    """Where ``use_2cta_instrs`` sits in ``_flash_attn_fwd``'s compile key, read from the installed source."""
    found = set()
    for function in ast.walk(ast.parse(inspect.getsource(interface))):
        if not (isinstance(function, ast.FunctionDef) and function.name == "_flash_attn_fwd"):
            continue
        for node in ast.walk(function):
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "compile_key" for t in node.targets)
                and isinstance(node.value, ast.Tuple)
            ):
                names = [e.id if isinstance(e, ast.Name) else None for e in node.value.elts]
                if "use_2cta_instrs" in names:
                    found.add(names.index("use_2cta_instrs"))
    return found.pop() if len(found) == 1 else None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA4 needs CUDA")
@pytest.mark.parametrize("padded", [False, True], ids=["full", "seqused_k"])
def test_two_cta_forward_runs_a_2cta_kernel_and_matches(monkeypatch, padded):
    """The path H3 takes on SM107, run on B200: FA4 enables 2-CTA there for the same reason."""
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 7)):
        pytest.skip("FA4's 2-CTA forward runs on SM100 and SM107")
    op = fa4.flash_attention_4
    assert op.two_cta_forward_available(), "the installed FA4 cannot lift its 2-CTA forward"
    if importlib.import_module("flash_attn.cute.utils")._fa_disable_2cta_cuda12:
        pytest.skip("FA4 keeps its 2-CTA forward off on CUDA 12")
    index = _two_cta_key_index(importlib.import_module("flash_attn.cute.interface"))
    assert index is not None, "the installed FA4's forward compile key shows no use_2cta_instrs"
    cache = _KeysLooked(fa4._flash_attn_fwd.compile_cache)
    monkeypatch.setattr(fa4._flash_attn_fwd, "compile_cache", cache)
    generator = torch.Generator(device=device).manual_seed(53)
    # 48 heads give 384 query blocks of 256 rows, more than half the SMs, so FA4 keeps one KV
    # split: a split-KV call never takes the 2-CTA forward.
    q, k, v = (
        torch.randn(1, 2048, 48, 128, dtype=torch.bfloat16, device=device, generator=generator)
        for _ in range(3)
    )
    lengths = torch.tensor([2000], dtype=torch.int32, device=device) if padded else None
    kwargs = dict(softmax_scale=0.088, seqused_k=lengths)
    reference, reference_lse = op.reference(q, k, v, **kwargs)
    for two_cta in (False, True):
        cache.keys.clear()
        out, lse = op(q, k, v, two_cta=two_cta, **kwargs)
        torch.cuda.synchronize(device)
        keys = set(cache.keys)
        assert keys, "the call looked up no FA4 forward kernel"
        assert {key[index] for key in keys} == {two_cta}, sorted(map(repr, keys))
        torch.testing.assert_close(out, reference, rtol=1e-2, atol=5e-3)
        torch.testing.assert_close(lse, reference_lse, rtol=1e-3, atol=1e-3)


@pytest.mark.cpu_only
def test_shared_fa4_backend_import_defaults_to_one_cta(monkeypatch, tmp_path):
    # A fresh vendor interface samples the environment during import, as FA4 does.
    # Load the backend in a fresh namespace so suite collection order cannot mask the default.
    spec = importlib.util.find_spec("tensorrt_llm._torch.visual_gen.attention.backends.flash_attn4")
    backend = importlib.util.module_from_spec(spec)
    cute = types.ModuleType("flash_attn.cute")
    cute.__path__ = [str(tmp_path)]
    vendor = types.ModuleType("flash_attn")
    vendor.cute = cute
    monkeypatch.setitem(sys.modules, "flash_attn", vendor)
    monkeypatch.setitem(sys.modules, "flash_attn.cute", cute)
    monkeypatch.delitem(sys.modules, "flash_attn.cute.interface", raising=False)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.tile_scheduler", None)
    (tmp_path / "interface.py").write_text(
        "import os\n_disable = os.environ.get('FA_DISABLE_2CTA')\n"
        "def _flash_attn_fwd(): return _disable\n"
    )
    # The backend also probes CuTe aliases. This test needs no installed CuTe kernels.
    cutlass = types.ModuleType("cutlass")
    cutlass.cute = types.ModuleType("cutlass.cute")
    cutlass.cute.core = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "cutlass", cutlass)
    monkeypatch.setitem(sys.modules, "cutlass.cute", cutlass.cute)
    monkeypatch.delenv("FA_DISABLE_2CTA", raising=False)
    try:
        spec.loader.exec_module(backend)
        assert backend._flash_attn_fwd() == "1"
    finally:
        # Remove only our fresh interface. Other dependencies may have imported normally.
        sys.modules.pop("flash_attn.cute.interface", None)
    assert "FA_DISABLE_2CTA" not in os.environ


@pytest.mark.cpu_only
@pytest.mark.parametrize("operator", [None, "0", "1"], ids=["unset", "operator-on", "operator-off"])
def test_fa4_import_with_2cta_off_leaves_environment(monkeypatch, operator):
    if operator is None:
        monkeypatch.delenv("FA_DISABLE_2CTA", raising=False)
    else:
        monkeypatch.setenv("FA_DISABLE_2CTA", operator)
    with cute_dsl_utils.fa4_import_with_2cta_off():
        assert os.environ["FA_DISABLE_2CTA"] == (operator or "1")
        with cute_dsl_utils.fa4_import_with_2cta_off():  # a second importer changes nothing
            assert os.environ["FA_DISABLE_2CTA"] == (operator or "1")
    assert os.environ.get("FA_DISABLE_2CTA") == operator


@pytest.mark.cpu_only
def test_tail_split_off_on_sm107_and_2cta(b200, monkeypatch):
    # On SM 107 (212 SMs), 56 heads x 37,880 rows (147 full 256-row blocks + 248 tail rows)
    # would trigger the 1-CTA round formula (ceil(56*147/212)=39 < ceil(56*148/212)=40),
    # even though 2-CTA (106 SM pairs, 512-row work tile) uses 40 waves for both 74 and 75 tiles.
    q_u1 = _FakeCudaTensor(1, 37880, 56)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=None: types.SimpleNamespace(multi_processor_count=212),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 7))
    assert fa4._tail_split_rows(q_u1, q_u1, q_u1, False) == 0

    # Even on SM 100 (148 SMs), the 2-CTA forward disables the 1-CTA tail split.
    q_u4 = _FakeCudaTensor(1, 37912, 14)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=None: types.SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    assert fa4._tail_split_rows(q_u4, q_u4, q_u4, False) == 37888
    monkeypatch.setattr(fa4, "_fa4_2cta_forward_enabled", lambda: True)
    assert fa4._tail_split_rows(q_u4, q_u4, q_u4, False) == 0

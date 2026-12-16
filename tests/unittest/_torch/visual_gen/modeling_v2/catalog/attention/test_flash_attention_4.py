# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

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

    def __init__(self, batch: int, seq: int, heads: int, dim: int = 128) -> None:
        self._shape = (batch, seq, heads, dim)

    def size(self, dim: int) -> int:
        return self._shape[dim]


@pytest.fixture
def b200(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(fa4, "_FA4_ONE_CTA", True)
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
        patch.setattr(fa4, "_FA4_ONE_CTA", False)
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
    # The environment, not fa4._FA4_ONE_CTA: the split asserted below checks how that flag is read.
    if os.environ.get("FA_DISABLE_2CTA") != "1" or capability not in ((10, 0), (10, 3)):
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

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
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device)[0] != 10:
        pytest.skip("the tail split applies to SM100-class GPUs")
    # A quarter of the SMs as heads and four full blocks per head: the tail call splits its keys.
    heads = torch.cuda.get_device_properties(device).multi_processor_count // 4
    generator = torch.Generator(device=device).manual_seed(41)
    q, k, v = (
        torch.randn(1, 1030, heads, 128, dtype=torch.bfloat16, device=device, generator=generator)
        for _ in range(3)
    )
    assert fa4._tail_split_rows(q, k, False) == 1024
    lengths = torch.tensor([1019], dtype=torch.int32, device=device)
    kwargs = dict(softmax_scale=0.09375, seqused_k=lengths)
    op = fa4.flash_attention_4
    out, lse = op(q, k, v, **kwargs)
    reference, reference_lse = op.reference(q, k, v, **kwargs)
    torch.testing.assert_close(out, reference, rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(lse, reference_lse, rtol=1e-3, atol=1e-3)

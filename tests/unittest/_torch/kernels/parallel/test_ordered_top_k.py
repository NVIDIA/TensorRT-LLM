# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bitwise tests of the ordered top-k kernel against ``torch.topk``: values, ids and their order."""

from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not torch.cuda.is_available() or not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("needs a CUDA device and the CuTe DSL", allow_module_level=True)

from tensorrt_llm._torch.kernels import ordered_top_k as dispatch
from tensorrt_llm._torch.kernels.blackwell.top_k import ordered_top_k as kernel

pytestmark = pytest.mark.skipif(
    torch.cuda.get_device_capability() not in kernel.SUPPORTED_CAPABILITIES,
    reason="the ordered top-k kernel runs on data-center Blackwell and Rubin",
)

ROWS = 56  # 8 requests of 7 draft tokens
TIED = ("ties", "all_equal")


def _logits(values: str, rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator("cuda").manual_seed(width + rows)
    x = torch.randn(rows, width, device="cuda", generator=generator)
    if values == "ties":
        x = (4 * x).round() / 4
    elif values == "all_equal":
        x = torch.zeros_like(x)
    elif values == "special":
        special = torch.tensor([float("nan"), float("inf"), float("-inf"), 0.0, -0.0]).cuda()
        columns = torch.randint(0, width, (rows, 5), device="cuda", generator=generator)
        x.scatter_(-1, columns, special.expand(rows, -1))
    return x.to(dtype)


def _bits(x: torch.Tensor) -> torch.Tensor:
    integers = {torch.bfloat16: torch.int16, torch.float32: torch.int32}
    return x.view(integers[x.dtype]) if x.dtype in integers else x


def _assert_bitwise(got, expected) -> None:
    for g, e in zip(got, expected, strict=True):
        assert g.dtype == e.dtype and g.shape == e.shape
        assert torch.equal(_bits(g), _bits(e))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("width", [8192, 248320], ids=["one_chunk", "chunked"])
@pytest.mark.parametrize("top_k", [5, 16, 32])
def test_matches_torch_topk(top_k, width, dtype):
    for values in ("randn", "special", *TIED):
        logits = _logits(values, ROWS, width, dtype)
        assert kernel.supports_logits(logits, top_k)
        _assert_bitwise(kernel.ordered_top_k(logits, top_k), torch.topk(logits, top_k, dim=-1))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("top_k", [2, 16])
def test_selected_signed_zeros(top_k, dtype):
    """``+0.0`` and ``-0.0`` tie, and each selected zero keeps its sign."""
    zeros = torch.zeros(top_k, dtype=dtype, device="cuda")
    zeros[1::2] = -0.0
    logits = torch.full((ROWS, kernel.MIN_WIDTH), -1.0, dtype=dtype, device="cuda")
    logits[0::2, :top_k] = zeros
    logits[1::2, :top_k] = -zeros
    assert kernel.supports_logits(logits, top_k)
    _assert_bitwise(kernel.ordered_top_k(logits, top_k), torch.topk(logits, top_k, dim=-1))


@pytest.mark.parametrize("top_k", [16, 32])
def test_shards_merge_to_the_torch_result(top_k, monkeypatch):
    """Four vocabulary shards, reduced and merged, on the kernel path and on the torch path."""
    ranks, shard = 4, 50512
    select = mock.Mock(wraps=kernel.ordered_top_k)
    merge = mock.Mock(wraps=kernel.merge_ordered_top_k)
    monkeypatch.setattr(kernel, "ordered_top_k", select)
    monkeypatch.setattr(kernel, "merge_ordered_top_k", merge)
    for values in ("randn", *TIED):
        logits = _logits(values, ROWS, ranks * shard, torch.bfloat16).view(8, 7, -1)
        shards = [s.contiguous() for s in logits.split(shard, dim=-1)]
        results = []
        for available in (True, False):
            monkeypatch.setattr(dispatch, "IS_CUTLASS_DSL_AVAILABLE", available)
            select.reset_mock()
            merge.reset_mock()
            pairs = [
                dispatch.shard_top_k_pairs(s, top_k, rank * shard) for rank, s in enumerate(shards)
            ]
            gathered = torch.cat(pairs, dim=-1)
            results.append((gathered, *dispatch.merge_top_k_pairs(gathered, top_k)))
            # Only the kernel path runs the kernel.
            assert select.call_count == (ranks if available else 0)
            assert merge.call_count == (1 if available else 0)
        _assert_bitwise(*results)


def test_dispatch_falls_back_to_torch():
    """Inputs that do not fit the kernel take ``torch.topk`` and keep their shape."""
    logits = _logits("ties", 14, 8192, torch.bfloat16).view(2, 7, 8192)
    unsupported = {
        "k above 32": (logits, 33),
        "width not a multiple of 8": (logits[..., :8188].contiguous(), 16),
        "narrow rows": (logits[..., :512].contiguous(), 16),
        "strided rows": (logits[..., ::2], 16),
        "short last chunk": (_logits("ties", 7, 8192 + 8, torch.bfloat16), 16),
        "FP16": (logits.half(), 16),
    }
    for reason, (x, top_k) in unsupported.items():
        assert not kernel.supports_logits(x, top_k), reason
        _assert_bitwise(dispatch.ordered_top_k(x, top_k), torch.topk(x, top_k, dim=-1))
    unaligned = _logits("ties", 1, 8192 + 8, torch.bfloat16)[:, 1:8193]
    assert unaligned.is_contiguous() and not kernel.supports_logits(unaligned, 16)
    assert kernel.supports_logits(logits, 16)
    _assert_bitwise(dispatch.ordered_top_k(logits, 16), torch.topk(logits, 16, dim=-1))


def test_strided_pairs_fall_back_to_torch(monkeypatch):
    """Strided pair rows take ``torch.topk``: the merge kernel reads a compact layout."""
    top_k, pairs = 16, 64
    merge = mock.Mock(wraps=kernel.merge_ordered_top_k)
    monkeypatch.setattr(kernel, "merge_ordered_top_k", merge)
    gathered = _logits("ties", 2 * ROWS, 2 * pairs, torch.float32)
    gathered[..., 0::2] = torch.arange(pairs, device="cuda")
    strided = gathered[::2]
    # Only the strides make the kernel refuse these rows.
    assert kernel.supports_pairs(strided.contiguous(), top_k)
    assert not kernel.supports_pairs(strided, top_k)
    values, selected = torch.topk(strided[..., 1::2], top_k, dim=-1)
    ids = strided[..., 0::2].gather(-1, selected).long()
    _assert_bitwise(dispatch.merge_top_k_pairs(strided, top_k), (values, ids))
    merge.assert_not_called()


def test_row_limit():
    """The kernel takes ``MAX_ROWS`` rows, and one more row takes ``torch.topk``."""
    top_k = 2
    for rows in (kernel.MAX_ROWS, kernel.MAX_ROWS + 1):
        fits = rows <= kernel.MAX_ROWS
        gathered = _logits("randn", rows, 4 * top_k, torch.float32)
        gathered[..., 0::2] = torch.arange(2 * top_k, device="cuda")
        assert kernel.supports_pairs(gathered, top_k) == fits
        values, selected = torch.topk(gathered[..., 1::2], top_k, dim=-1)
        ids = gathered[..., 0::2].gather(-1, selected).long()
        _assert_bitwise(dispatch.merge_top_k_pairs(gathered, top_k), (values, ids))
        logits = torch.empty((rows, kernel.MIN_WIDTH), dtype=torch.bfloat16, device="cuda")
        assert kernel.supports_logits(logits, top_k) == fits
    with pytest.raises(ValueError, match="rows"):
        kernel.merge_ordered_top_k(gathered, top_k)
    with pytest.raises(ValueError, match="rows"):
        kernel.ordered_top_k(logits, top_k)


def test_width_limit():
    """A tied row with too many chunk candidates for the kernel takes ``torch.topk``."""
    top_k = 32
    widest = kernel.MAX_CHUNK_CANDIDATES // top_k * kernel.CHUNK
    logits = torch.zeros((1, widest + kernel.CHUNK), dtype=torch.bfloat16, device="cuda")
    assert kernel.supports_logits(logits[:, :widest], top_k)
    assert not kernel.supports_logits(logits, top_k)
    _assert_bitwise(dispatch.ordered_top_k(logits, top_k), torch.topk(logits, top_k, dim=-1))
    with pytest.raises(ValueError, match="candidates"):
        kernel.ordered_top_k(logits, top_k)


def test_replays_from_a_cuda_graph():
    logits = _logits("ties", ROWS, 131072, torch.bfloat16)
    kernel.ordered_top_k(logits, 16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = kernel.ordered_top_k(logits, 16)
    logits.copy_(_logits("special", ROWS, 131072, torch.bfloat16))
    graph.replay()
    _assert_bitwise(got, torch.topk(logits, 16, dim=-1))

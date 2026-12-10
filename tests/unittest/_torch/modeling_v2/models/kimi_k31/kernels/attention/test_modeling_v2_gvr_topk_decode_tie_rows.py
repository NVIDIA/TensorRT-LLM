# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family's deterministic GVR top-K kernels on tie-heavy rows.

A K-th score inside a tie class of most of the row (unwritten KV pages score 0) takes the
whole-row degenerate path of the main and cluster families. Each row's selected set must equal
the reference (ties at the K-th score to the smaller index), and a second launch must repeat the
output, order included.
"""

from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the GVR top-K kernels are CuTe DSL kernels", allow_module_level=True)
if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
    pytest.skip("the family's GVR top-K kernels run on SM100 / SM103", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (  # noqa: E402
    gvr_topk_decode_host as gvr,
)


def _order_keys(values: torch.Tensor) -> torch.Tensor:
    """The kernels' total order on fp32 (sign-aware bit key, +0.0 above -0.0), in int64."""
    bits = values.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(bits >= 0x80000000, 0xFFFFFFFF - bits, bits | 0x80000000)


@pytest.fixture
def compilers(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    """Record the specialization passed to each real compiler on a fresh launcher lookup."""
    device = gvr._device()
    main = Mock(wraps=device.get_compiled)
    cluster = Mock(wraps=device.get_compiled__clus)
    monkeypatch.setattr(gvr, "_VARLEN_CACHE", {})
    monkeypatch.setattr(device, "get_compiled", main)
    monkeypatch.setattr(device, "get_compiled__clus", cluster)
    return main, cluster


def _assert_route(compilers: tuple[Mock, Mock], cluster_size: int, split: bool = False) -> None:
    main, cluster = compilers
    (launcher,) = gvr._VARLEN_CACHE.values()
    assert launcher[0] == ("clus" if cluster_size else "main")
    if cluster_size:
        cluster.assert_called_once()
        assert cluster.call_args.args[0][4] == cluster_size
    else:
        main.assert_called_once()
        tpl = main.call_args.args[0]
        assert tpl[5] == split and (tpl[-1] > 1) == split


def _fill(row: torch.Tensor, n: int, pattern: str, k: int, gen: torch.Generator) -> None:
    row[:n] = 0.0
    if pattern == "zero_prefix":  # generated tokens only at the end of the row
        tail = min(1500, n // 8)
        row[n - tail : n] = torch.randn(tail, generator=gen, device="cuda")
    elif pattern == "few_above":  # a third of the top-K above the tie class, anywhere
        pos = torch.randperm(n, generator=gen, device="cuda")[: k // 3]
        row[pos] = 1.0
    elif pattern == "scattered_high":
        # More than K scores exceed the dominant value. The upper tie spans ranks.
        pos = torch.randperm(n - 1, generator=gen, device="cuda")[: 2 * k - 1] + 1
        row[pos] = 1.0
        row[pos[::4]] = 2.0
        row[n - 1] = 3.0


@pytest.mark.parametrize("pattern", ["equal", "zero_prefix", "few_above", "scattered_high"])
@pytest.mark.parametrize(
    "kv,next_n,cr,k,cluster_size,split",
    [
        ([180000] * 10, 5, 1, 2048, 0, False),
        ([180000], 5, 1, 2048, 0, True),
        ([1048512] * 16, 2, 4, 512, 4, False),
        ([1048512] * 32, 2, 4, 1024, 2, False),
    ],
    ids=["k2048_rows50", "k2048_split", "k512_clus4", "k1024_clus2"],
)
def test_tie_heavy_rows(
    kv: list[int],
    next_n: int,
    cr: int,
    k: int,
    cluster_size: int,
    split: bool,
    pattern: str,
    compilers: tuple[Mock, Mock],
) -> None:
    rows = len(kv) * next_n
    n_r = [(kv[r // next_n] - next_n + r % next_n + 1) // cr for r in range(rows)]
    max_seq_len = max(kv)
    npad = (max_seq_len // cr + 63) // 64 * 64
    gen = torch.Generator(device="cuda").manual_seed(rows + k)
    logits = torch.full((rows, npad), 3e38, dtype=torch.float32, device="cuda")
    for r in range(rows):
        _fill(logits[r], n_r[r], pattern, k, gen)
    kv_lens = torch.tensor(kv, dtype=torch.int32, device="cuda")
    out = []
    for _ in range(2):
        indices = torch.full((rows, k), -5, dtype=torch.int32, device="cuda")
        gvr.run_varlen(logits, kv_lens, indices, max_seq_len, next_n=next_n, compress_ratio=cr)
        out.append(indices)
    torch.cuda.synchronize()
    _assert_route(compilers, cluster_size, split)
    assert torch.equal(out[0], out[1]), "the second launch changed the output"
    for r in range(rows):
        n = n_r[r]
        ref = torch.sort(-_order_keys(logits[r, :n]), stable=True).indices[:k]
        got = out[0][r].to(torch.int64)
        assert torch.equal(torch.sort(got).values, torch.sort(ref).values), f"row {r}"


# MV2-EXCEPTION(unit-test): partial top bins can leave deterministic output slots unwritten.
@pytest.mark.parametrize(
    "rows,n,k,cluster_size",
    [(64, 131072, 512, 2), (32, 262144, 512, 4), (50, 180000, 2048, 0)],
    ids=["cluster2", "cluster4", "main"],
)
def test_partial_score_bin(
    rows: int, n: int, k: int, cluster_size: int, compilers: tuple[Mock, Mock]
) -> None:
    """Refine a partial FP32_MAX bin and select the smallest indices in the boundary tie."""
    if k == 2048:
        row = torch.linspace(-3, -2, n, device="cuda")
        cols = torch.arange(n, device="cuda")
        high = cols[(cols % 128 >= 56) & (cols % 128 < 64)][: k + 1]
        row[55] = -1.125
    else:
        row = torch.full((n,), -2.0, device="cuda")
        high = torch.arange(32, 32 + k + 1, device="cuda")
        row[16] = -1.125
    row[high] = torch.finfo(row.dtype).max
    logits = row.repeat(rows, 1)
    patterns = 1
    if k == 512:
        patterns = 4
        # 3,000 winners exceed the 2,048-entry crossing buffer.
        logits[1::patterns] = 0
        logits[1::patterns, 1] = 1
        logits[1::patterns, -2999:] = 1
        # The first score may be an outlier, or the two agreeing probes may be outliers.
        logits[2::patterns] = 0
        logits[2::patterns, 0] = 5
        logits[3::patterns] = 0
        logits[3::patterns, [n // 4, n // 2]] = 5
    lens = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    out = torch.full((rows, k), -7, dtype=torch.int32, device="cuda")
    gvr.run_varlen(logits, lens, out, n)
    _assert_route(compilers, cluster_size)
    for offset in range(patterns):
        expected = logits[offset].argsort(descending=True, stable=True)[:k].sort().values
        actual = out[offset::patterns].sort(dim=1).values
        assert torch.equal(actual, expected.expand_as(actual))


def test_tie_probe_above_kth():
    """Every probe sees a high score, but all highs combined fill only half the output."""
    rows, n, k, envelope = 40, 32768, 2048, 180000
    width = (envelope + 63) // 64 * 64
    logits = torch.full((rows, width), 3e38, dtype=torch.float32, device="cuda")
    logits[:, :n] = 0
    logits[:, :n:32] = 1
    lengths = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    out = torch.full((rows, k), -7, dtype=torch.int32, device="cuda")
    gvr.run_varlen(logits, lengths, out, envelope, compress_ratio=1)
    expected = logits[0, :n].argsort(descending=True, stable=True)[:k].sort().values
    assert torch.equal(out.sort(dim=1).values, expected.expand_as(out))


@pytest.mark.skipif(torch.cuda.get_device_capability() != (10, 0), reason="fixed width on SM100")
def test_split_bitmap_width_two_last_word(compilers: tuple[Mock, Mock]) -> None:
    rows, n, k = 16, 131072, 2048
    row = (torch.arange(n, device="cuda") * 257 % 262147).float()
    row[-1] = 1e6
    logits = row.repeat(rows, 1)
    lens = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    out = torch.full((rows, k), -7, dtype=torch.int32, device="cuda")
    gvr.run_varlen(logits, lens, out, n)
    _assert_route(compilers, cluster_size=0, split=True)
    assert compilers[0].call_args.kwargs["bitmap_log_width"] == 2
    expected = row.argsort(descending=True, stable=True)[:k].sort().values
    assert torch.equal(out, expected.expand_as(out))


def test_split_bitmap_compile_width():
    get_compiled = gvr._device().get_compiled
    tpl = (1024, 4, 1, 256, 2, True, False, 1, 0, 2)
    for width in (-1, 1, 4):
        with pytest.raises(ValueError, match="bitmap_log_width"):
            get_compiled(tpl, fused_k=2048, bitmap_log_width=width)
    for width in (0, 2, 3):
        assert callable(get_compiled(tpl, fused_k=2048, bitmap_log_width=width))


@pytest.mark.parametrize(
    "envelope,max_live",
    [(131087, 131087), (262145, 262145), (262144, 262145)],
    ids=["mixed_scores", "bitmap_boundary", "padded_replay"],
)
def test_split_bitmap_replay_and_remap(envelope, max_live):
    """The envelope fixes the bitmap width while device row lengths vary on replay."""
    k = 2048
    width = (max_live + 63) // 64 * 64
    logits = torch.zeros((1, width), device="cuda")
    if max_live == 262145:
        logits[:, max_live - 1] = 1  # Only the longer row includes this winner.
    else:
        logits[:, 7::47] = 1
        logits[:, envelope - 15 : envelope] = 3
    logits[:, max_live:] = float("inf")
    lens = torch.tensor([envelope], dtype=torch.int32, device="cuda")
    local = torch.empty((1, k), dtype=torch.int32, device="cuda")
    pool = torch.empty_like(local)
    block_size = 64
    table = torch.arange((width + block_size - 1) // block_size, dtype=torch.int32, device="cuda")
    remap = (table.flip(0).unsqueeze(0), block_size, block_size * 2, 1)

    def run():
        gvr.run_varlen(logits, lens, local, envelope, compress_ratio=1)
        assert gvr.run_varlen(logits, lens, pool, envelope, compress_ratio=1, remap=remap)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for n in (max_live - 1, max_live, 32783, k + 3, k - 1):
        lens.fill_(n)
        local.fill_(-7)
        pool.fill_(-7)
        graph.replay()
        count = min(k, n)
        ids = torch.argsort(logits[0, :n], descending=True, stable=True)[:count].sort().values
        expected = remap[0][0, ids // block_size] * (2 * block_size) + ids % block_size + block_size
        assert torch.equal(local[0, :count], ids)
        assert torch.equal(pool[0, :count], expected)
        assert (local[0, count:] == -1).all() and (pool[0, count:] == -1).all()

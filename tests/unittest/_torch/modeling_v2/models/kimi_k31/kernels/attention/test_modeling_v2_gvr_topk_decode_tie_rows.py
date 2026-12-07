# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family's deterministic GVR top-K kernels on tie-heavy rows.

A K-th score inside a tie class of most of the row (unwritten KV pages score 0) takes the
whole-row degenerate path of the main and cluster families. Each row's selected set must equal
the reference (ties at the K-th score to the smaller index), and a second launch must repeat the
output, order included.
"""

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
        row[-1] = 3.0


@pytest.mark.parametrize("pattern", ["equal", "zero_prefix", "few_above", "scattered_high"])
@pytest.mark.parametrize(
    "kv,next_n,cr,k",
    [
        ([180000] * 8, 5, 1, 2048),  # one CTA per row
        ([180000], 5, 1, 2048),  # SPLIT: the last CTA runs the whole-row path
        ([1048512] * 16, 2, 4, 512),  # four-CTA cooperative tie path
        ([1048512] * 32, 2, 4, 1024),  # 2-CTA clusters
    ],
    ids=["k2048_rows40", "k2048_split", "k512_clus4", "k1024_clus2"],
)
def test_tie_heavy_rows(kv, next_n, cr, k, pattern):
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
    assert torch.equal(out[0], out[1]), "the second launch changed the output"
    for r in range(rows):
        n = n_r[r]
        ref = torch.sort(-_order_keys(logits[r, :n]), stable=True).indices[:k]
        got = out[0][r].to(torch.int64)
        assert torch.equal(torch.sort(got).values, torch.sort(ref).values), f"row {r}"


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


def test_split_bitmap_replay_and_remap():
    """The envelope fixes the bitmap width while device row lengths vary on replay."""
    k, envelope, width = 2048, 131087, 131136
    logits = torch.zeros((1, width), device="cuda")
    logits[:, 7::47] = 1
    logits[:, envelope - 15 : envelope] = 3
    logits[:, envelope:] = float("inf")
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
    for n in (envelope, 32783, k + 3, k - 1):
        lens.fill_(n)
        graph.replay()
        count = min(k, n)
        ids = torch.argsort(logits[0, :n], descending=True, stable=True)[:count].sort().values
        expected = remap[0][0, ids // block_size] * (2 * block_size) + ids % block_size + block_size
        assert torch.equal(local[0, :count], ids)
        assert torch.equal(pool[0, :count], expected)
        assert (local[0, count:] == -1).all() and (pool[0, count:] == -1).all()

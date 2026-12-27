# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 cells of the native trtllm-gen sliding-window verify attention against the native path's reference."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_fmha_sliding import (
    FmhaSlidingAttention,
    ergo_fmha_sliding,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


@pytest.fixture(scope="module")
def plan() -> FmhaSlidingAttention:
    return FmhaSlidingAttention(
        torch.device("cuda", torch.cuda.current_device()), get_env_enable_pdl()
    )


@pytest.mark.parametrize("cell", ergo_fmha_sliding.CELLS, ids=lambda c: c.why)
def test_fmha_sliding(
    cell: Cell,
    plan: FmhaSlidingAttention,
    certifying: Callable[[OpWrapper], None],  # noqa: F811
) -> None:
    rng = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    n, batch = cell.spec["length"], cell.spec["batch"]
    # The last request is graph padding: no KV, no pool writes.
    lengths = [n + 7 * r for r in range(batch - 1)] + [0]
    table, pool = _window_pages(lengths, plan.kv_heads, rng)
    width = plan.heads * 128
    packed = width + 2 * plan.kv_heads * 128
    qkv = torch.randn(9 * batch, packed + 8, device="cuda", generator=rng).bfloat16()[:, :packed]
    out = torch.full((9 * batch, width), torch.nan, device="cuda", dtype=torch.bfloat16)
    lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    args = plan, qkv, pool, table, lens, out
    extra = _norm_args(lengths, rng) if cell.spec.get("fused") else {}
    # Capture before the op is armed: its input checks read the lengths on the host.
    replayed = _replayed(*args, **extra) if cell.spec.get("graph") else None
    certifying(ergo_fmha_sliding)
    raw = qkv.clone()
    expected, cache = ergo_fmha_sliding.reference(*args, **extra)
    actual, written = ergo_fmha_sliding(*args, **extra)
    if extra:
        # Values are copied; normalized keys round to BF16 next to the FP64 norm's.
        assert torch.equal(qkv.view(torch.int16), raw.view(torch.int16))
        diff = written.view(torch.int16) != cache.view(torch.int16)
        changed = diff.flatten(1).any(1).nonzero().flatten()
        values = table[:, 1].flatten()
        assert not torch.isin(changed, values[values >= 0]).any()
        if changed.numel():
            assert_within_ulp(
                written[changed].reshape(-1, 128),
                cache[changed].reshape(-1, 128),
                element_ulp=2.0,
                rms_ulp=0.5,
            )
    else:
        # The append writes the bytes the native append writes, and nothing for padding.
        assert torch.equal(written.view(torch.uint8), cache.view(torch.uint8))
    real = 9 * (batch - 1)
    torch.testing.assert_close(actual[:real], expected[:real], atol=0.012, rtol=0.017)
    if replayed is not None:
        graph_out, graph_pool = replayed
        assert torch.equal(graph_out[:real].view(torch.int16), actual[:real].view(torch.int16))
        assert torch.equal(graph_pool.view(torch.int16), written.view(torch.int16))


def _window_pages(
    lengths: list[int], kv_heads: int, rng: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shuffled page tables of only each request's final window, and a random pool for those pages."""
    batch = len(lengths)
    end = (max(lengths) + 31) // 32
    table = torch.full((batch, 2, end + 3), -1, device="cuda", dtype=torch.int32)
    pages = 0
    for r, length in enumerate(lengths):
        first, last = max(0, length - 512 - 8) // 32, (length + 31) // 32
        if r == batch - 1:
            # The last request is graph padding: one unused page of each kind.
            first, last = 0, 1
        live = last - first
        table[r, :, first:last] = torch.arange(pages, pages + 2 * live, device="cuda").view(2, live)
        pages += 2 * live
    # Pages in a shuffled order, as a pool hands them out.
    order = torch.randperm(pages, device="cuda", generator=rng).to(torch.int32)
    table = torch.where(table >= 0, order[table.clamp(min=0).long()], table)
    pool = torch.randn(pages + 2, kv_heads, 32, 128, device="cuda", generator=rng).bfloat16()
    return table, pool


def _norm_args(lengths: list[int], rng: torch.Generator) -> dict:
    """q/k norm weights and eps, and the verify rows' RoPE positions."""
    weight = (1.0 + 0.2 * torch.randn(2, 128, device="cuda", generator=rng)).contiguous()
    rows = torch.arange(9, dtype=torch.int32, device="cuda")
    positions = torch.cat([(n - 9 + rows).clamp(min=0) for n in lengths]).contiguous()
    return dict(qk_norm=(weight, 1e-12), rope=(positions, 1_000_000.0))


def _replayed(
    plan: FmhaSlidingAttention,
    qkv: torch.Tensor,
    pool: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    out: torch.Tensor,
    **extra,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Output and pool of a graph captured on zero rows and lengths, then replayed on the real ones."""
    rows, lens, pages = torch.zeros_like(qkv), torch.zeros_like(lengths), pool.clone()
    result = torch.empty_like(out)
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # The warm-up call compiles the append launch outside the capture.
        ergo_fmha_sliding(plan, qkv, pool.clone(), table, lengths, torch.empty_like(out), **extra)
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            ergo_fmha_sliding(plan, rows, pages, table, lens, result, **extra)
    rows.copy_(qkv)
    lens.copy_(lengths)
    graph.replay()
    torch.cuda.synchronize()
    return result, pages


# At long positions the approximate RoPE drifts from FP64, so only this test checks raw rows there.
@pytest.mark.parametrize("batch, length", [(10, 600), (12, 600), (16, 600), (16, 327680)])
def test_fused_norm_matches_two_launches(
    plan: FmhaSlidingAttention, batch: int, length: int
) -> None:
    """Raw rows with `qk_norm` give the pool bytes and output of `ergo_qk_norm` + the plain op and stay raw."""
    from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_qk_norm import ergo_qk_norm

    rng = torch.Generator(device="cuda").manual_seed(batch + length)
    lengths = [length + 13 * r for r in range(batch - 1)] + [0]
    table, pool = _window_pages(lengths, plan.kv_heads, rng)
    qkv = torch.randn(9 * batch, 80 * 128, device="cuda", generator=rng).bfloat16()
    weight = torch.rand(2, 128, device="cuda", generator=rng) + 0.5
    lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    positions = (
        lens.repeat_interleave(9) - 9 + torch.arange(9, device="cuda").repeat(batch)
    ).clamp(min=0)
    two_qkv, two_pool = qkv.clone(), pool.clone()
    ergo_qk_norm(
        two_qkv, weight, 1e-12, 64, 8, 128, position_ids=positions, base=1e6, group_rows=True
    )
    two_out = torch.empty(9 * batch, 64 * 128, device="cuda", dtype=torch.bfloat16)
    ergo_fmha_sliding(plan, two_qkv, two_pool, table, lens, two_out)
    one_qkv, one_pool = qkv.clone(), pool.clone()
    one_out = torch.empty_like(two_out)
    extra = dict(qk_norm=(weight, 1e-12), rope=(positions.int(), 1e6))
    ergo_fmha_sliding(plan, one_qkv, one_pool, table, lens, one_out, **extra)
    real = 9 * (batch - 1)
    assert torch.equal(one_qkv.view(torch.int16), qkv.view(torch.int16))
    assert torch.equal(one_pool.view(torch.int16), two_pool.view(torch.int16))
    assert torch.equal(one_out[:real].view(torch.int16), two_out[:real].view(torch.int16))

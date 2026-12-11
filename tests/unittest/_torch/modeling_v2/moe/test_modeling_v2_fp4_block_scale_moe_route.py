# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""trtllm::fp4_block_scale_moe_route + trtllm::fp4_block_scale_moe_prerouted against the stock op.

The route op is the stock FP4 block-scale MoE op's routing kernel for pre-routed ids, run on its
own; the prerouted op runs FC1 / FC2 on the tables it writes. Together they must run the stock
call (do_finalize=False, same tile and config): the same slots, and every slot's FC2 row bitwise
the stock op's (each op's own expanded->permuted table names the row). The geometry is the TEP4
NVFP4 layer's 64-expert window of 256 experts, top 8, at the decode row counts of 5..96 requests
(40..768 rows), at the stock fallback tile and at the 64-token tile the expert tactic pin serves.
The tables also satisfy the invariants the grouped GEMMs read: one CTA per tile of every local
expert, each CTA's row limit inside its expert's rows, and every local slot's permuted row naming
its token.
"""

import pytest
import torch

__extra_import_path__ = ["."]
from test_modeling_v2_fp4_block_scale_moe_runner import (  # noqa: E402 - needs the path declared above
    DEV,
    _build,
    _rand_activation,
    _scalars,
)

EXPERTS, TOP_K, WINDOW = 256, 8, 64
HIDDEN, INTER = 2048, 1024
TILES = (8, 16, 32, 64, 128, 256)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not hasattr(torch.ops.trtllm, "fp4_block_scale_moe_route")
    or not hasattr(torch.ops.trtllm, "fp4_block_scale_moe_prerouted"),
    reason="needs a GPU and a build that registers trtllm::fp4_block_scale_moe_route / _prerouted",
)


def _stock_tile(rows: int, window: int) -> int:
    """run_moe's fallback tile: nextPowerOfTwo(rows * top_k / local experts), clamped."""
    avg = rows * TOP_K / window
    tile = 1
    while tile < avg:
        tile *= 2
    return min(max(tile, TILES[0]), TILES[-1])


def _stock(args, data, sf, ids, wts, o1, o1g, o2, offset, tile, config, method):
    # Every argument positionally, the trailing output (None) too: a custom class method takes
    # no defaults.
    return torch.classes.trtllm.FP4BlockScaleMoERunner(0).run_moe(
        None,
        None,
        data,
        sf,
        args["gemm1_weights"],
        args["gemm1_weights_scale"],
        None,
        None,
        None,
        None,
        args["gemm2_weights"],
        args["gemm2_weights_scale"],
        None,
        o1,
        o1g,
        o2,
        EXPERTS,
        TOP_K,
        None,
        None,
        INTER,
        offset,
        WINDOW,
        None,
        method,
        False,
        [tile, config],
        wts,
        ids,
        None,
    )


def _check_tables(tables, ids, offset, tile):
    """The invariants the grouped GEMMs read, from the host copies of the tables."""
    e2p, p2t, c2b, c2m, nnc, tnp, _ = (t.cpu() for t in tables)
    rows = ids.shape[0]
    flat = ids.cpu().reshape(-1)
    local = (flat >= offset) & (flat < offset + WINDOW)
    counts = torch.bincount((flat[local] - offset).long(), minlength=WINDOW)
    ctas = int(((counts + tile - 1) // tile).sum())
    assert int(nnc.reshape(-1)[0]) == ctas
    assert int(tnp.reshape(-1)[0]) == ctas * tile
    e2p = e2p.reshape(-1)
    assert torch.equal(e2p >= 0, local), "a slot runs on the wrong rank"
    for slot in local.nonzero().flatten().tolist():
        assert int(p2t[e2p[slot]]) == slot // TOP_K, "a permuted row names another token"
        cta = int(e2p[slot]) // tile
        assert int(c2b[cta]) == int(flat[slot]) - offset, "a row sits in another expert's tile"
        assert int(e2p[slot]) < int(c2m[cta]), "a row lies past its CTA's row limit"
    assert len(set(e2p[local].tolist())) == int(local.sum()), "two slots share a permuted row"
    del rows


@pytest.mark.parametrize("method", [1, 2])
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("rows", [40, 96, 264, 520, 640, 768])
def test_route_then_prerouted_matches_stock(rows, pinned, method):
    args, ref = _build(WINDOW, HIDDEN, INTER, seed=rows)
    gen = ref["gen"]
    data, sf, _ = _rand_activation(rows, HIDDEN, 1.0, gen)
    sf = sf.view(torch.float8_e4m3fn)
    # Global ids, distinct per row; this rank owns experts [offset, offset + 64).
    offset = 64
    ids = torch.stack(
        [torch.randperm(EXPERTS, device=DEV, generator=gen)[:TOP_K] for _ in range(rows)]
    ).to(torch.int32)
    wts = torch.rand(rows, TOP_K, device=DEV, generator=gen).to(torch.bfloat16)
    o1, o1g, o2 = _scalars(WINDOW, 1.0, 1.0)
    tile = 64 if pinned else _stock_tile(rows, WINDOW)
    config = torch.ops.trtllm.fp4_block_scale_moe_default_config(
        tile, TOP_K, HIDDEN, INTER, WINDOW, rows, 0
    )

    stock = _stock(args, data, sf, ids, wts, o1, o1g, o2, offset, tile, config, method)
    tables = torch.ops.trtllm.fp4_block_scale_moe_route(
        ids, wts, EXPERTS, TOP_K, None, None, offset, WINDOW, None, tile, method
    )
    assert len(tables) == 7
    pre = torch.ops.trtllm.fp4_block_scale_moe_prerouted(
        data,
        sf,
        args["gemm1_weights"],
        args["gemm1_weights_scale"],
        args["gemm2_weights"],
        args["gemm2_weights_scale"],
        o1,
        o1g,
        o2,
        ids,
        wts,
        *tables,
        EXPERTS,
        TOP_K,
        INTER,
        offset,
        WINDOW,
        tile,
        config,
        0,
    )
    torch.cuda.synchronize()
    _check_tables(tables, ids, offset, tile)
    s_out, s_e2p = stock[0], stock[2].reshape(-1)
    p_out, p_e2p = pre[0], pre[2].reshape(-1)
    assert torch.equal(s_e2p >= 0, p_e2p >= 0), "the two calls run different slots"
    local = (s_e2p >= 0).nonzero().flatten()
    assert local.numel() > 0
    assert torch.equal(
        s_out[s_e2p[local].long()].view(torch.int16), p_out[p_e2p[local].long()].view(torch.int16)
    ), "a slot's FC2 row differs from the stock op's"


def test_route_runs_inside_a_cuda_graph():
    """Captured on a side stream, as the decode graphs capture it: the replay writes the tables."""
    rows, tile, offset = 768, 64, 0
    gen = torch.Generator(device=DEV).manual_seed(7)
    ids = torch.stack(
        [torch.randperm(EXPERTS, device=DEV, generator=gen)[:TOP_K] for _ in range(rows)]
    ).to(torch.int32)
    wts = torch.rand(rows, TOP_K, device=DEV, generator=gen).to(torch.bfloat16)
    eager = torch.ops.trtllm.fp4_block_scale_moe_route(
        ids, wts, EXPERTS, TOP_K, None, None, offset, WINDOW, None, tile, 1
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        torch.ops.trtllm.fp4_block_scale_moe_route(
            ids, wts, EXPERTS, TOP_K, None, None, offset, WINDOW, None, tile, 1
        )
        with torch.cuda.graph(graph, stream=stream):
            captured = torch.ops.trtllm.fp4_block_scale_moe_route(
                ids, wts, EXPERTS, TOP_K, None, None, offset, WINDOW, None, tile, 1
            )
    torch.cuda.current_stream().wait_stream(stream)
    for t in captured:
        t.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    _check_tables(captured, ids, offset, tile)
    # Counts and the per-slot expert membership do not depend on arrival order.
    assert torch.equal(captured[4].cpu(), eager[4].cpu())
    assert torch.equal(captured[5].cpu(), eager[5].cpu())
    assert torch.equal(captured[0].cpu() >= 0, eager[0].cpu() >= 0)


def test_route_refuses_bad_arguments():
    ids = torch.zeros(40, TOP_K, dtype=torch.int32, device=DEV)
    wts = torch.zeros(40, TOP_K, dtype=torch.bfloat16, device=DEV)
    with pytest.raises(RuntimeError, match="tile_tokens_dim"):
        torch.ops.trtllm.fp4_block_scale_moe_route(
            ids, wts, EXPERTS, TOP_K, None, None, 0, WINDOW, None, 12, 1
        )
    with pytest.raises(RuntimeError, match="bfloat16"):
        torch.ops.trtllm.fp4_block_scale_moe_route(
            ids, wts.float(), EXPERTS, TOP_K, None, None, 0, WINDOW, None, 64, 1
        )
    with pytest.raises(RuntimeError, match="local expert window"):
        torch.ops.trtllm.fp4_block_scale_moe_route(
            ids, wts, EXPERTS, TOP_K, None, None, 224, WINDOW, None, 64, 1
        )

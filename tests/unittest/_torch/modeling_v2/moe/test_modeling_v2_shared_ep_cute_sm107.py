# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared-EP CuteDSL expert call on SM 107 against trtllm::fp4_block_scale_moe_prerouted.

Both compute the unfinalized expert call of one shared-EP rank over its stack window (16 rows without EPLB, 32 with
it): the prerouted op at the stock token tile, ``SharedEpCuteExperts`` (the Rubin gather FC1 + ``store_permuted``
FC2) at 128-row tiles over the same activation, weights and scales. The permuted spaces differ, so every
(token, slot) row that runs here is mapped through each call's own expanded->permuted table: the slots must agree
and every slot's BF16 FC2 row must be bitwise equal. The CuteDSL call is also replayed from a CUDA graph with new
activations and must equal its eager result.
"""

import importlib

import pytest
import torch

__extra_import_path__ = ["."]
from test_modeling_v2_fp4_block_scale_moe_prerouted import _stock_tile, _tables  # noqa: E402
from test_modeling_v2_fp4_block_scale_moe_runner import (  # noqa: E402 - needs the path declared above
    DEV,
    _build,
    _rand_activation,
)

from tensorrt_llm._utils import get_sm_version  # noqa: E402

EXPERTS, TOP_K, HIDDEN = 256, 8, 4096
TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="the SM 107 CuteDSL expert call needs a Rubin GPU",
)


def _cute_module():
    return importlib.import_module(f"{TARGET}.ops.moe.shared_ep_cute_experts")


def _layer(window: int, inter: int, seed: int):
    args, ref = _build(window, HIDDEN, inter, seed=seed)
    gen = ref["gen"]
    # distinct per-expert scalars, so a swapped or misindexed alpha shows
    fc31_alpha = 0.5 + torch.rand(window, device=DEV, generator=gen)
    fc31_scale_c = fc31_alpha * (0.5 + torch.rand(window, device=DEV, generator=gen))
    fc2_alpha = 0.5 + torch.rand(window, device=DEV, generator=gen)
    stack = dict(
        w3_w1_weight=args["gemm1_weights"],
        w3_w1_weight_scale=args["gemm1_weights_scale"],
        w2_weight=args["gemm2_weights"],
        w2_weight_scale=args["gemm2_weights_scale"],
        fc31_alpha=fc31_alpha,
        fc31_scale_c=fc31_scale_c,
        fc2_alpha=fc2_alpha,
    )
    return stack, gen


def _routing(rows: int, window: int, gen):
    """Distinct global ids per row; the slots with an id below ``window`` run on this rank (stack-local ids)."""
    ids = torch.stack(
        [torch.randperm(EXPERTS, device=DEV, generator=gen)[:TOP_K] for _ in range(rows)]
    )
    # every third row gets a local slot (if it has none), as a busy shared domain gives every rank work
    hot = torch.randint(0, window, (rows,), device=DEV, generator=gen)
    has = (ids < window).any(1)
    ids[:, 0] = torch.where(~has & (torch.arange(rows, device=DEV) % 3 == 0), hot, ids[:, 0])
    return ids.to(torch.int32)


def _prerouted(data, sf, stack, ids, window, inter):
    tile = _stock_tile(ids.shape[0], window)
    config = torch.ops.trtllm.fp4_block_scale_moe_default_config(
        tile, TOP_K, HIDDEN, inter, window, ids.shape[0], 0
    )
    t = _tables(ids, tile, window)
    wts = torch.ones(ids.shape, dtype=torch.bfloat16, device=DEV)
    zeros = torch.zeros(ids.numel(), dtype=torch.int32, device=DEV)
    out = torch.ops.trtllm.fp4_block_scale_moe_prerouted(
        data,
        sf.view(torch.float8_e4m3fn),
        stack["w3_w1_weight"],
        stack["w3_w1_weight_scale"].view(torch.float8_e4m3fn),
        stack["w2_weight"],
        stack["w2_weight_scale"].view(torch.float8_e4m3fn),
        stack["fc31_scale_c"],
        stack["fc31_alpha"],
        stack["fc2_alpha"],
        ids,
        wts,
        t["e2p"],
        t["p2t"],
        t["c2b"],
        t["c2m"],
        t["nnc"],
        t["tnp"],
        zeros,
        EXPERTS,
        TOP_K,
        inter,
        0,
        window,
        tile,
        config,
        0,
    )
    return out[0], out[2].reshape(-1)


def _cute_meta(ids, window, cute):
    t = _tables(ids, cute.TILE, window)
    return dict(c2b=t["c2b"], c2m=t["c2m"], p2t=t["p2t"], nnc=t["nnc"]), t["e2p"].reshape(-1)


@pytest.mark.parametrize("window", [16, 32])
@pytest.mark.parametrize("inter", [1024, 2048])
@pytest.mark.parametrize("rows", [32, 64, 128, 512, 1024])
def test_sm107_cute_rows_equal_prerouted(window, inter, rows):
    cute = _cute_module()
    stack, gen = _layer(window, inter, seed=rows + window + inter)
    data, sf, _ = _rand_activation(rows, HIDDEN, 1.0, gen)
    ids = _routing(rows, window, gen)
    p_out, p_e2p = _prerouted(data, sf, stack, ids, window, inter)
    experts = cute.SharedEpCuteExperts(window, inter, rows, torch.device(DEV))
    assert experts.sm107
    meta, c_e2p = _cute_meta(ids, window, cute)
    assert meta["c2b"].numel() * cute.TILE <= experts.out.shape[0], (
        "the call's tables outgrow the FC2 buffer"
    )
    experts.alphas(stack)
    c_out = experts(data, sf, stack, meta)
    torch.cuda.synchronize()
    assert torch.equal(p_e2p >= 0, c_e2p >= 0), "the two calls run different slots"
    local = (p_e2p >= 0).nonzero().flatten()
    assert local.numel() > 0
    c_rows = c_out[c_e2p[local].long()]
    p_rows = p_out[p_e2p[local].long()]
    diff = (c_rows.view(torch.int16) != p_rows.view(torch.int16)).any(1)
    assert not bool(diff.any()), (
        f"{int(diff.sum())} of {local.numel()} slot rows differ; max abs "
        f"{(c_rows.float() - p_rows.float()).abs().max().item()}, max ref {p_rows.float().abs().max().item()}"
    )


def test_sm107_cute_graph_replay():
    cute = _cute_module()
    window, inter, rows = 16, 1024, 128
    stack, gen = _layer(window, inter, seed=7)
    experts = cute.SharedEpCuteExperts(window, inter, rows, torch.device(DEV))
    experts.prepare(stack, rows)
    data, sf, _ = _rand_activation(rows, HIDDEN, 1.0, gen)
    ids = _routing(rows, window, gen)
    meta, e2p = _cute_meta(ids, window, cute)
    s_data, s_sf = data.clone(), sf.clone()
    experts.alphas(stack)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        experts(s_data, s_sf, stack, meta)
        with torch.cuda.graph(graph, stream=stream):
            g_out = experts(s_data, s_sf, stack, meta)
    torch.cuda.current_stream().wait_stream(stream)
    data2, sf2, _ = _rand_activation(rows, HIDDEN, 1.0, gen)
    s_data.copy_(data2)
    s_sf.copy_(sf2)
    graph.replay()
    torch.cuda.synchronize()
    local = (e2p >= 0).nonzero().flatten()
    replay = g_out[e2p[local].long()].clone()
    eager = experts(data2, sf2, stack, meta)[e2p[local].long()]
    torch.cuda.synchronize()
    assert torch.equal(replay.view(torch.int16), eager.view(torch.int16))

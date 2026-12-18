# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dflash_fixup_fast.fixup (TRTLLM_DFLASH_FIXUP_FAST) against the compiled block_upper_triangle_fixup, bit for bit.

The served drafter's shapes (block 8, 8 KV heads, 4 query heads per KV head, head dim 128), 1 to 64 requests, the
three kinds of later-key masks (none, the whole upper triangle, a band), contiguous inputs and the served layout (q /
k / v as column slices of one qkv row per token), large scores, non-finite inputs, and CUDA graph replay.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

BS, H, G, D = 8, 8, 4, 128
SCALE = D**-0.5


def _mods():
    from tensorrt_llm._torch.models import dflash_fixup_fast
    from tensorrt_llm._torch.models.modeling_dflash import block_upper_triangle_fixup

    return dflash_fixup_fast, block_upper_triangle_fixup


def _later(window):
    off = torch.arange(BS, device="cuda")
    return (off[None, :] > off[:, None]).tril(window)


def _inputs(B, seed, served_layout, q_scale=2.0, poison=False):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    if served_layout:
        width = (H * G + 2 * H) * D
        qkv = (torch.randn(B * BS, width, device="cuda", generator=g) * q_scale).to(torch.bfloat16)
        q = qkv[:, : H * G * D].view(B, BS, H, G, D)
        k = qkv[:, H * G * D : (H * G + H) * D].view(B, BS, H, D)
        v = qkv[:, (H * G + H) * D :].reshape(B, BS, H, D)
    else:
        q = (torch.randn(B, BS, H, G, D, device="cuda", generator=g) * q_scale).to(torch.bfloat16)
        k = (torch.randn(B, BS, H, D, device="cuda", generator=g) * q_scale).to(torch.bfloat16)
        v = torch.randn(B, BS, H, D, device="cuda", generator=g).to(torch.bfloat16)
    out = (
        torch.randn(B * BS, H * G, D, device="cuda", generator=g)
        .to(torch.bfloat16)
        .view(B, BS, H, G, D)
    )
    lse = (torch.randn(B * BS, H * G, device="cuda", generator=g) * 3 + 4).view(B, BS, H, G)
    if poison:
        q[0, 0, 0, 0, 17] = float("nan")
        k[0, 3, 1, 5] = float("inf")
        out[0, 1, 2, 1, 90] = float("-inf")
        lse[0, 0, 1, 3] = float("-inf")
    return out, lse, q, k, v


def _same(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.view(torch.int16), b.view(torch.int16))
    )


@pytest.mark.parametrize("served_layout", [False, True])
@pytest.mark.parametrize("window", [0, BS - 1, 2])
@pytest.mark.parametrize("B", [1, 2, 3, 5, 8, 13, 22, 29, 30, 32, 64])
def test_fixup_fast_is_the_compiled_fixup(B, window, served_layout):
    ff, stock = _mods()
    later = _later(window)
    with torch.inference_mode():
        for seed in range(2):
            out, lse, q, k, v = _inputs(
                B, 1000 * B + 10 * window + seed + (500 if served_layout else 0), served_layout
            )
            assert ff.usable(out, lse, q, k, v, later)
            ref = stock(out, lse, q, k, v, SCALE, later)
            got = ff.fixup(out, lse, q, k, v, SCALE, later)
            torch.cuda.synchronize()
            assert _same(ref, got), (
                B,
                window,
                served_layout,
                seed,
                int((ref.view(torch.int16) != got.view(torch.int16)).sum()),
            )


@pytest.mark.parametrize("case", ["large_scores", "non_finite"])
def test_fixup_fast_extremes(case):
    ff, stock = _mods()
    later = _later(BS - 1)
    with torch.inference_mode():
        for B in (5, 29):
            out, lse, q, k, v = _inputs(
                B,
                77 + B,
                True,
                q_scale=16.0 if case == "large_scores" else 2.0,
                poison=case == "non_finite",
            )
            ref = stock(out, lse, q, k, v, SCALE, later)
            got = ff.fixup(out, lse, q, k, v, SCALE, later)
            torch.cuda.synchronize()
            assert _same(ref, got), (case, B)


# The candidates inductor's reduction heuristic generates for the compiled build's reduction kernel (size hints x 8192,
# r0_ 8: XBLOCK, R0_BLOCK, warps); its autotuner picks one per process by timing.
_RED_CANDIDATES = [(2, 8, 2), (16, 8, 2), (64, 8, 4), (8, 8, 2), (64, 4, 8)]


@pytest.mark.parametrize("window", [0, BS - 1, 2])
def test_reduction_kernel_does_not_depend_on_the_autotuned_config(window):
    """Whichever candidate the compiled build's autotuner picks, the reduction gives the same bits."""
    import triton

    ff, _ = _mods()
    later = _later(window)
    B = 29
    g = torch.Generator(device="cuda")
    g.manual_seed(window)
    scores = torch.randn(B * H, BS * G, BS, device="cuda", generator=g) * 30
    xnumel = B * H * BS * G
    outs = []
    for xb, rb, nw in _RED_CANDIDATES:
        smax = torch.empty(xnumel, device="cuda")
        ssum = torch.empty(xnumel, device="cuda")
        probs = torch.empty(B * H, BS * G, BS, dtype=torch.bfloat16, device="cuda")
        ff._softmax_lse_kernel[(triton.cdiv(xnumel, xb),)](
            later,
            scores,
            SCALE,
            smax,
            ssum,
            probs,
            BS,
            G,
            xnumel,
            BS,
            XBLOCK=xb,
            R0_BLOCK=rb,
            num_warps=nw,
            num_stages=1,
        )
        outs.append((smax, ssum, probs))
    torch.cuda.synchronize()
    for cfg, (smax, ssum, probs) in zip(_RED_CANDIDATES[1:], outs[1:]):
        assert torch.equal(smax.view(torch.int32), outs[0][0].view(torch.int32)), cfg
        assert torch.equal(ssum.view(torch.int32), outs[0][1].view(torch.int32)), cfg
        assert torch.equal(probs.view(torch.int16), outs[0][2].view(torch.int16)), cfg


def test_fixup_fast_graph_replay():
    ff, stock = _mods()
    later = _later(BS - 1)
    B = 29
    with torch.inference_mode():
        out, lse, q, k, v = _inputs(B, 5, True)
        ff.fixup(out, lse, q, k, v, SCALE, later)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            res = ff.fixup(out, lse, q, k, v, SCALE, later)
        for seed in (6, 7, 8):
            new = _inputs(B, seed, True)
            for dst, src in zip((out, lse, q, k, v), new):
                dst.copy_(src)
            graph.replay()
            torch.cuda.synchronize()
            assert _same(stock(out, lse, q, k, v, SCALE, later), res), seed


def test_fixup_fast_usable_rejects():
    ff, _ = _mods()
    later = _later(BS - 1)
    out, lse, q, k, v = _inputs(4, 1, False)
    with torch.inference_mode():
        assert ff.usable(out, lse, q, k, v, later)
        assert not ff.usable(out.float(), lse, q, k, v, later)
        assert not ff.usable(out, lse, q[..., :96], k, v, later)
        assert not ff.usable(out, lse, q, k, v, later.int())
        assert not ff.usable(out, torch.cat((lse, lse), -1)[..., ::2], q, k, v, later)
        assert not ff.usable(
            out[:, :4], lse[:, :4], q[:, :4], k[:, :4], v[:, :4], later[:4, :4].contiguous()
        )
    with torch.enable_grad():
        assert not ff.usable(out, lse, q, k, v, later)

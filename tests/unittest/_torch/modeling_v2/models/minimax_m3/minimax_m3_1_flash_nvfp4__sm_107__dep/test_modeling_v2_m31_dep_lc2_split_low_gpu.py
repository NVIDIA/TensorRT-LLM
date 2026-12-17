# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP LC2 decode's split floor on an SM107 GPU.

At 4 KV heads the LC2 op runs the split grid from 9 rows (two requests of 8 rows) and the cluster grid below; its rows,
MXFP8 hand-off and swizzled scales are bitwise the cluster kernel's at 16..32 rows (long, short, page-edge and
zero-length requests), with and without PDL, eagerly and replayed from a CUDA graph. On a 212-SM GPU the 16-row split
runs the slim grid-1 instance (one wave at 5 CTAs per SM), bitwise the cluster for every grid-1 variant. Through the
hook at 32 expert-parallel ranks the 16-row step runs the cluster grid (the split from 17 rows), bitwise the same rows.
"""

from typing import List

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    lc2_decode,
    merge_mxfp8,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or lc2_decode.lc2_op() is None,
    reason="needs an SM107 GPU and the LC2 op",
)

KV_HEADS, HEADS, HEAD_DIM, PAGE, TOPK, QLEN = 4, 64, 128, 128, 16, 8
#: The merge grid's template arguments (MXFP8 hand-off, early trigger) in the served form and in the plain form.
MERGE_OVERLAP, MERGE_PLAIN = "true,true", "true,false"
WIDTH = HEADS * HEAD_DIM
SM_SCALE = HEAD_DIM**-0.5

#: Per-request contexts of each step (0 = a CUDA-graph padding request): 2..4 requests per rank.
STEPS = {
    "r16_long": [176_008, 179_998],
    "r16_pad": [178_000, 0],
    "r24_mixed": [173_960, 1_500, 2_049],
    "r32_edges": [128 * 16, 128 * 16 + 1, 128 * 17 - 1, 129],
}


def _step(ctx: List[int], seed: int):
    gen = torch.Generator().manual_seed(seed)
    blocks = [max(1, (c + PAGE - 1) // PAGE) for c in ctx]
    pages = sum(blocks) + 1
    data = torch.randint(
        0, 256, (pages, 2, KV_HEADS, PAGE, HEAD_DIM // 2), dtype=torch.uint8, generator=gen
    )
    scales = torch.randint(
        0x28, 0x48, (pages, 2, KV_HEADS, PAGE, HEAD_DIM // 16), dtype=torch.uint8, generator=gen
    )
    table = torch.zeros(len(ctx), max(blocks), dtype=torch.int32)
    base = 1
    for b, n in enumerate(blocks):
        table[b, :n] = torch.randperm(n, generator=gen).to(torch.int32) + base
        base += n
    rows = len(ctx) * QLEN
    topk = torch.full((KV_HEADS, rows, TOPK), -1, dtype=torch.int32)
    for b, c in enumerate(ctx):
        for i in range(QLEN):
            kv_len = max(c - QLEN + i + 1, 0)
            nb = (kv_len + PAGE - 1) // PAGE
            for h in range(KV_HEADS):
                if nb == 0:
                    # A padding request's rows: whatever the select left there; the kernels take no slot.
                    topk[h, b * QLEN + i] = torch.randint(
                        0, blocks[b], (TOPK,), dtype=torch.int32, generator=gen
                    )
                    continue
                own = nb - 1
                hist = torch.randperm(own, generator=gen)[: TOPK - 1].tolist() if own else []
                sel = sorted(set(hist) | {own})
                topk[h, b * QLEN + i, : len(sel)] = torch.tensor(sel, dtype=torch.int32)
                # Stale in-range ids past the row's real top-k: no kernel may read them as selections.
                topk[h, b * QLEN + i, len(sel) :] = torch.randint(
                    0, blocks[b], (TOPK - len(sel),), dtype=torch.int32, generator=gen
                )
    q = (torch.randn(rows, HEADS, HEAD_DIM, generator=gen) * 2.0).to(torch.float8_e4m3fn)
    dev = "cuda"
    return dict(
        q=q.to(dev),
        k=data[:, 0].to(dev),
        v=data[:, 1].to(dev),
        ksc=scales[:, 0].to(dev),
        vsc=scales[:, 1].to(dev),
        kgs=torch.full((1,), 0.75, device=dev),
        vgs=torch.full((1,), 0.85, device=dev),
        topk=topk.to(dev),
        table=table.to(dev),
        seq=torch.tensor(ctx, dtype=torch.int32, device=dev),
    )


def _buffers(rows: int):
    out = torch.full((rows, WIDTH), 7.0, dtype=torch.bfloat16, device="cuda")
    q8 = torch.full((rows, WIDTH), 0x55, dtype=torch.uint8, device="cuda")
    sf = torch.full(
        (128 * (WIDTH // 32) * ((rows + 127) // 128),), 0x33, dtype=torch.uint8, device="cuda"
    )
    return out, q8, sf


def _call(op, s, out, q8, sf, use_pdl, linear=False, seq=None, allow_split=True):
    op(
        s["q"].view(torch.uint8),
        s["k"],
        s["v"],
        s["ksc"],
        s["vsc"],
        s["kgs"],
        s["vgs"],
        s["topk"],
        s["table"],
        s["seq"] if seq is None else seq,
        out,
        q8,
        sf,
        WIDTH // 128,
        QLEN,
        SM_SCALE,
        linear,
        use_pdl,
        False,
        None,
        allow_split,
    )


def _kernel_names(fn) -> List[str]:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]


@pytest.fixture(scope="module", autouse=True)
def _reserve():
    family_ops().minimax_m3_sm107_tp2_sparse_decode_lc_prepare(
        torch.empty(0, device="cuda"), KV_HEADS
    )


@pytest.mark.parametrize("name", list(STEPS))
def test_the_split_from_two_requests_is_bitwise_the_cluster(name):
    """From 9 rows the serving op runs the split grid (with and without PDL, eagerly and replayed from a graph) and
    writes the cluster kernel's rows, MXFP8 bytes and swizzled scales bit for bit."""
    s = _step(STEPS[name], seed=len(name))
    rows = s["q"].shape[0]
    assert rows >= lc2_decode.SPLIT_MIN_ROWS == 9
    ref = _buffers(rows)
    _call(lc2_decode.lc2_op(), s, *ref, False, allow_split=False)
    for use_pdl in (False, True):
        got = _buffers(rows)
        names = _kernel_names(lambda: _call(lc2_decode.lc2_op(), s, *got, use_pdl))
        assert any("m3_lcs_attn_" in n for n in names), names
        assert not any("m3_lc_attn_kernel" in n for n in names), names
        if torch.cuda.get_device_properties(0).multi_processor_count == 212:
            slim = any("m3_lcs_attn_slim_kernel" in n for n in names)
            assert slim == (rows == 16), (rows, names)
        for a, b in zip(got, ref):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (name, use_pdl)
    got = _buffers(rows)
    _call(lc2_decode.lc2_op(), s, *got, True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        _call(lc2_decode.lc2_op(), s, *got, True)
    for _ in range(2):
        for t, fill in zip(got, (7.0, 0x55, 0x33)):
            t.fill_(fill)
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(got, ref):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (name, "graph")


def test_the_slim_split_is_bitwise_the_cluster_without_the_hand_off_and_with_the_linear_softmax():
    """At 16 rows (the slim instance on a 212-SM GPU) every grid-1 variant (BF16 output only / with the MXFP8 hand-off,
    log-domain / linear softmax) writes the cluster kernel's bytes, with and without PDL."""
    s = _step(STEPS["r16_pad"], seed=11)
    s16 = _step(STEPS["r16_long"], seed=12)
    on_212 = torch.cuda.get_device_properties(0).multi_processor_count == 212
    for step in (s, s16):
        for linear in (False, True):
            for mxfp8 in (False, True):
                ref = _buffers(16)
                ref = ref if mxfp8 else (ref[0], None, None)
                _call(lc2_decode.lc2_op(), step, *ref, False, linear, allow_split=False)
                for use_pdl in (False, True):
                    got = _buffers(16)
                    got = got if mxfp8 else (got[0], None, None)
                    names = _kernel_names(
                        lambda got=got, use_pdl=use_pdl: _call(
                            lc2_decode.lc2_op(),
                            step,
                            *got,
                            use_pdl,
                            linear,
                        )
                    )
                    assert any("m3_lcs_attn_" in n for n in names), names
                    if on_212:
                        assert any("m3_lcs_attn_slim_kernel" in n for n in names), names
                    for a, b in zip(got, ref):
                        if a is not None:
                            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
                                linear,
                                mxfp8,
                                use_pdl,
                            )


# --- The hook at 32 ranks clusters 16 rows only ---------------------------------------------------------------------

#: Per-request contexts of the 8 / 16 / 24 / 32-row hook steps.
WIDE_EP_STEPS = {
    8: [178_000],
    16: STEPS["r16_long"],
    24: STEPS["r24_mixed"],
    32: STEPS["r32_edges"],
}


def _hook_once(s, rows):
    out = torch.full((rows, HEADS, HEAD_DIM), 7.0, dtype=torch.bfloat16, device="cuda")
    snaps = []

    def run():
        lc2_decode.dep_lc2_decode(
            s["q"],
            s["k"],
            s["v"],
            s["topk"],
            s["table"],
            s["seq"],
            sm_scale=SM_SCALE,
            output=out,
            decode_query_len=QLEN,
            k_block_scale=s["ksc"],
            v_block_scale=s["vsc"],
            k_global_scale=s["kgs"],
            v_global_scale=s["vgs"],
        )
        handoff = merge_mxfp8.buffers(rows, out.device)
        if handoff is not None:
            snaps.extend([handoff[0].view(torch.uint8).clone(), handoff[1].clone()])

    names = _kernel_names(run)
    return [out.view(torch.uint8).clone()] + snaps, names


@pytest.mark.parametrize("rows", [8, 16, 24, 32])
def test_the_hook_at_32_ranks_clusters_only_the_16_row_step_bitwise(monkeypatch, rows):
    """Through the hook (MXFP8 hand-off reserved): at 32 ranks the 16-row step runs the cluster grid and 24 / 32 rows
    the split; at 8 ranks 16 rows split. Rows and hand-off bytes match at 8 and 32 ranks; rows match the cluster op."""
    monkeypatch.setattr(lc2_decode, "DEP_OWNT", False)
    monkeypatch.setattr(lc2_decode, "msa_fi_op", lambda: None)
    monkeypatch.setattr(lc2_decode, "_PAD_ROWS", None)
    monkeypatch.setattr(lc2_decode, "_EP_SIZE", 0)
    monkeypatch.setattr(merge_mxfp8, "_BUFFERS", {})
    merge_mxfp8.reserve(torch.empty(0, device="cuda").device)
    s = _step(WIDE_EP_STEPS[rows], seed=200 + rows)
    ref = _buffers(rows)
    _call(lc2_decode.lc2_op(), s, *ref, False, allow_split=False)
    torch.cuda.synchronize()
    got = {}
    for ep in (8, 32):
        lc2_decode.set_ep_size(ep)
        got[ep], names = _hook_once(s, rows)
        cluster = any("m3_lc_attn_kernel" in n for n in names)
        split = any("m3_lcs_attn_" in n for n in names)
        want_split = rows >= 9 and not (ep == 32 and rows == 16)
        assert (cluster, split) == (not want_split, want_split), (ep, rows, names)
    assert len(got[8]) == len(got[32]) >= 1
    for a, b in zip(got[8], got[32]):
        assert torch.equal(a, b), rows
    assert torch.equal(got[32][0].view(-1), ref[0].view(torch.uint8).view(-1)), rows

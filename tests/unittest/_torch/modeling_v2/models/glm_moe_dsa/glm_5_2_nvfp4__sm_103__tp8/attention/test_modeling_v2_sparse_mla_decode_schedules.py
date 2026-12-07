# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""sparse_mla_decode's two schedules produce the same bits.

The split-per-CTA schedule (one CTA per 128-key split, a 16-CTA cluster per row) and the grouped
schedule (a cluster of C = 2..8 CTAs per row, each owning 16/C splits and 512/C output dims) run
the same per-split arithmetic and merge the 16 splits in the same FP32 order, so every output
element must be bitwise equal between them and with the library's automatic selection, eager and
under CUDA graph replay. Inputs: random e4m3 queries and pool rows (normal values and any finite
byte), index lists whose MTP rows share most entries or are independent, causal lengths that
truncate the lists, -1 entries, repeated pool rows, and rows with no usable entry.
"""

import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="needs an SM100 or SM103 GPU",
)

HEADS, QK, V, TOP_K = 8, 576, 512, 2048
CLUSTERS = range(2, 9)


def _ops():
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tp8 import (
        native_ops,
    )

    if not native_ops.sparse_mla_decode_supported(torch.cuda.current_device()):
        pytest.skip("the device cannot launch the split-per-CTA kernel")
    return native_ops


def _e4m3(shape, gen, raw):
    if not raw:
        return (
            torch.randn(shape, generator=gen, device="cuda")
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
    b = torch.randint(0, 256, shape, generator=gen, device="cuda", dtype=torch.int32)
    return torch.where((b & 0x7F) == 0x7F, b - 1, b).to(torch.uint8)  # no NaN bytes


def _case(rows, seq_len_q, seed, overlap=0.8, raw=False, kv_len=None, neg_frac=0.0, repeats=False):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    seqs = rows // seq_len_q
    ctx = 8192
    pool = _e4m3((ctx * seqs, QK), gen, raw)
    q = _e4m3((rows, HEADS, QK), gen, raw)
    idx = torch.empty(rows, TOP_K, dtype=torch.int32, device="cuda")
    keep = int(overlap * TOP_K)
    for s in range(seqs):
        # The rows of a sequence keep `keep` entries of a shared base list and draw the rest from
        # the sequence's other pool rows.
        perm = torch.randperm(ctx, generator=gen, device="cuda")
        base, others = perm[:TOP_K], perm[TOP_K:]
        for r in range(seq_len_q):
            fresh = others[
                torch.randperm(others.numel(), generator=gen, device="cuda")[: TOP_K - keep]
            ]
            sel = torch.cat(
                [base[torch.randperm(TOP_K, generator=gen, device="cuda")[:keep]], fresh]
            )
            idx[s * seq_len_q + r] = (
                sel[torch.randperm(TOP_K, generator=gen, device="cuda")] + s * ctx
            )
    if repeats:
        idx = torch.randint(0, 64, idx.shape, generator=gen, device="cuda", dtype=torch.int32)
    if neg_frac:
        idx = torch.where(torch.rand(idx.shape, generator=gen, device="cuda") < neg_frac, -1, idx)
    lens = [ctx] * seqs if kv_len is None else [kv_len] * seqs
    scale = 1.0 / math.sqrt(QK) * math.log2(math.e) * (1e-4 if raw else 1.0)
    return dict(
        q=q,
        pool=pool,
        idx=idx,
        seq_len_q=seq_len_q,
        bmm1=torch.tensor([1.0, scale], device="cuda"),
        bmm2=torch.tensor([0.75], device="cuda"),
        lens=torch.tensor(lens, dtype=torch.int32, device="cuda"),
    )


def _run(op, c, *extra):
    out = torch.empty(c["q"].shape[0], HEADS * V, dtype=torch.bfloat16, device="cuda")
    op(
        c["q"],
        c["pool"].data_ptr(),
        c["idx"],
        c["bmm1"],
        c["bmm2"],
        c["lens"],
        c["seq_len_q"],
        out,
        *extra,
    )
    return out


def _assert_all_equal(ops, c):
    ref = _run(ops.sparse_mla_decode_schedule, c, 1, 16)
    outs = {"auto": _run(ops.sparse_mla_decode, c)}
    for cs in CLUSTERS:
        outs[f"grouped C{cs}"] = _run(ops.sparse_mla_decode_schedule, c, 2, cs)
    torch.cuda.synchronize()
    for name, out in outs.items():
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), name


@pytest.mark.parametrize("rows", [6, 12, 24, 36, 42, 48, 60])
@pytest.mark.parametrize("overlap,raw", [(0.85, False), (0.0, False), (0.85, True)])
def test_schedules_bitwise(rows, overlap, raw):
    ops = _ops()
    for seed in range(3):
        _assert_all_equal(ops, _case(rows, 6, seed * 101 + rows, overlap=overlap, raw=raw))


@pytest.mark.parametrize(
    "kv_len,neg_frac", [(100, 0.0), (2047, 0.0), (2049, 0.1), (6, 0.0), (8192, 1.0)]
)
def test_schedules_bitwise_masking(kv_len, neg_frac):
    ops = _ops()
    for rows in (12, 36, 48):
        _assert_all_equal(ops, _case(rows, 6, rows + kv_len, kv_len=kv_len, neg_frac=neg_frac))
    _assert_all_equal(ops, _case(36, 6, 7, repeats=True))


@pytest.mark.parametrize("rows", [1, 7, 23, 37, 64])
def test_schedules_bitwise_one_row_per_sequence(rows):
    ops = _ops()
    _assert_all_equal(ops, _case(rows, 1, rows, overlap=0.0, kv_len=3000))


def test_schedules_bitwise_cuda_graph():
    ops = _ops()
    rows = 36
    c = _case(rows, 6, 1)
    outs = [torch.empty(rows, HEADS * V, dtype=torch.bfloat16, device="cuda") for _ in range(2)]

    def calls():
        ops.sparse_mla_decode(
            c["q"], c["pool"].data_ptr(), c["idx"], c["bmm1"], c["bmm2"], c["lens"], 6, outs[0]
        )
        ops.sparse_mla_decode_schedule(
            c["q"],
            c["pool"].data_ptr(),
            c["idx"],
            c["bmm1"],
            c["bmm2"],
            c["lens"],
            6,
            outs[1],
            1,
            16,
        )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        calls()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            calls()
    torch.cuda.current_stream().wait_stream(s)
    for seed in range(3):
        fresh = _case(rows, 6, 50 + seed, raw=seed == 1)
        for key in ("q", "pool", "idx", "bmm1", "bmm2", "lens"):
            c[key].copy_(fresh[key])
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16)), seed
        assert torch.equal(
            outs[0].view(torch.int16),
            _run(ops.sparse_mla_decode_schedule, c, 1, 16).view(torch.int16),
        )

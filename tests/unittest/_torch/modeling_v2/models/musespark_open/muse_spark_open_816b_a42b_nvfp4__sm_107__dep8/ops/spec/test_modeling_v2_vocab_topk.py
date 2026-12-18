# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry vocab_topk (gen lever ``drafter_topk_fused``): every cell of ``VocabTopK.CELLS``
against ``torch.topk(x, 16, dim=-1)`` (the entry's ``reference``), values bit for bit (NaN payloads included) and
indices equal, as [rows, V] and as the drafter's [B, 7, V], eagerly and as a CUDA-graph replay."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec.vocab_topk import (  # noqa: E501
    TOP_K,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec.vocab_topk import (  # noqa: E501
    vocab_topk as op,
)

__extra_import_path__ = ["../../../../..", "."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "vocab_topk requires a CUDA device"
VOCAB = 202048


def make_inputs(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = spec["rows"]
    if spec.get("ties"):
        x = torch.randint(-6, 7, (rows, VOCAB), generator=g, device="cuda").float() * 0.5
    elif spec.get("saturated"):
        x = 20.0 * torch.tanh(torch.randn(rows, VOCAB, generator=g, device="cuda") * 50)
    else:
        x = torch.randn(rows, VOCAB, generator=g, device="cuda") * 4
    if spec.get("zeros_top"):
        x = -x.abs() - 1.0
        cols = torch.randint(0, VOCAB, (rows, 24), generator=g, device="cuda")
        x.scatter_(1, cols[:, :12], 0.0)
        x.scatter_(1, cols[:, 12:], -0.0)
    if spec.get("clustered"):
        # rows alternate: the 16 largest values start at a 16-aligned column (one group of the first stage's
        # threshold filter) or one column later (two groups), anywhere in the row incl. the last chunk
        starts = torch.randint(0, (VOCAB - 32) // 16, (rows,), generator=g, device="cuda") * 16
        starts = starts + (torch.arange(rows, device="cuda") % 2)
        cols = starts[:, None] + torch.arange(16, device="cuda")[None, :]
        x.scatter_(
            1, cols, 100.0 + torch.arange(16, device="cuda", dtype=torch.float32).expand(rows, 16)
        )
    if spec.get("special"):
        cols = torch.randint(0, VOCAB, (rows, 6), generator=g, device="cuda")
        x.scatter_(1, cols[:, :2], float("nan"))
        x.scatter_(1, cols[:, 2:3], float("inf"))
        x.scatter_(1, cols[:, 3:4], float("-inf"))
        x.scatter_(1, cols[:, 4:5], 0.0)
        x.scatter_(1, cols[:, 5:6], -0.0)
        x[0, 7] = float("nan")  # a second NaN payload
        x.view(torch.int32)[0, 7] = 0x7FC00001
    return x.contiguous()


def check(out, ref):
    (v, i), (rv, ri) = out, ref
    assert torch.equal(i, ri), f"{int((i != ri).sum())} indices differ"
    assert torch.equal(v.view(torch.int32), rv.view(torch.int32)), "values differ"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):  # noqa: F811  (pytest fixture)
    certifying(op)
    x = make_inputs(cell.spec, zlib.crc32(cell.why.encode()))
    op.is_valid(x, TOP_K)
    check(op(x, TOP_K), op.reference(x, TOP_K))
    if x.shape[0] % 7 == 0:  # the drafter's [B, 7, V] layout
        x3 = x.view(-1, 7, VOCAB)
        check(op(x3, TOP_K), op.reference(x3, TOP_K))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        op(x, TOP_K)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = op(x, TOP_K)
    graph.replay()
    torch.cuda.synchronize()
    check(replay, op.reference(x, TOP_K))


def test_is_valid_refuses():
    x = torch.zeros(2, 64, device="cuda")
    with pytest.raises(ValueError, match="serves k"):
        op.is_valid(x, 8)
    with pytest.raises(ValueError, match="contiguous CUDA FP32"):
        op.is_valid(x.half(), TOP_K)

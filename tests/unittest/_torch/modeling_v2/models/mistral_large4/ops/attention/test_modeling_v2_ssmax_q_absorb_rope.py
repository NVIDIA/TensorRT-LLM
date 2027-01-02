# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for ``ssmax_q_absorb_rope``."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_q_absorb_rope import (  # noqa: E501
    HEAD_DIM,
    KV_LORA_RANK,
    LAT_DIM,
    ROPE_DIM,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_q_absorb_rope import (
    ssmax_q_absorb_rope as op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling_fused_q import (  # noqa: E501
    ssmax_scaling_fused_q,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "ssmax_q_absorb_rope requires a CUDA device"

POISON = 0x7FA5


def _seed(text: str) -> int:
    return zlib.crc32(text.encode())


def _build(spec: dict, seed: int, *, pos_dtype: torch.dtype = torch.int32):
    g = torch.Generator(device="cuda").manual_seed(seed)
    tokens, heads, rope = spec["tokens"], spec["heads"], spec["rope"]
    nope = ROPE_DIM if rope else HEAD_DIM
    q = (torch.randn((tokens, heads, HEAD_DIM), device="cuda", generator=g) * 0.5).to(
        torch.bfloat16
    )
    k_b = (torch.randn((heads, nope, KV_LORA_RANK), device="cuda", generator=g) * 0.05).to(
        torch.bfloat16
    )
    positions = torch.randint(
        0, spec["max_seq_len"], (tokens,), device="cuda", generator=g, dtype=pos_dtype
    )
    positions[0] = spec["max_seq_len"] - 1
    s = torch.empty((heads,), device="cuda").uniform_(*spec["s_range"], generator=g).bfloat16()
    b = torch.empty((heads,), device="cuda").uniform_(*spec["b_range"], generator=g).bfloat16()
    rope_table = None
    if spec.get("apply_rope", False):
        table_len = 4096
        positions = positions % table_len
        angles = torch.rand((table_len, ROPE_DIM // 2), device="cuda", generator=g) * 6.2831853
        rope_table = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()
    fq = torch.full((tokens, heads, LAT_DIM), POISON, dtype=torch.int16, device="cuda").view(
        torch.bfloat16
    )
    return q, k_b, positions, s, b, fq, rope_table


def _assert_parity(got: torch.Tensor, ref: torch.Tensor, what: str) -> None:
    diff = (got.float() - ref.float()).abs()
    max_diff = float(diff.max().item())
    cos = float(
        torch.nn.functional.cosine_similarity(
            got.float().reshape(1, -1), ref.float().reshape(1, -1)
        ).item()
    )
    assert max_diff <= 1e-3 and cos >= 0.99999, f"{what}: max_diff={max_diff}, cos={cos}"
    assert torch.equal(got.contiguous().view(torch.int16), ref.contiguous().view(torch.int16)), (
        f"{what}: not bit-exact (max_diff={max_diff})"
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    spec, seed = cell.spec, _seed(cell.why)
    q, k_b, positions, s, b, fq, rope_table = _build(spec, seed)
    if spec["graph"]:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            op(q, k_b, positions, s, b, fq.clone(), spec["rope"], rope_table=rope_table)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op(q, k_b, positions, s, b, fq, spec["rope"], rope_table=rope_table)
        fresh_q, fresh_kb, fresh_pos, _, _, _, _ = _build(spec, seed + 1)
        q.copy_(fresh_q)
        k_b.copy_(fresh_kb)
        positions.copy_(fresh_pos)
        fq.view(torch.int16).fill_(POISON)
        graph.replay()
        torch.cuda.synchronize()
        eager_fq = torch.full_like(fq.view(torch.int16), POISON).view(torch.bfloat16)
        op(q, k_b, positions, s, b, eager_fq, spec["rope"], rope_table=rope_table)
        _assert_parity(fq, eager_fq, "cuda-graph replay vs eager")
    certifying(op)
    q_before = q.clone()
    fq.view(torch.int16).fill_(POISON)
    out = op(q, k_b, positions, s, b, fq, spec["rope"], rope_table=rope_table)
    assert out.data_ptr() == fq.data_ptr()
    assert torch.equal(q, q_before), "ssmax_q_absorb_rope must not mutate q"
    ref = op.reference(q, k_b, positions, s, b, fq, spec["rope"], rope_table=rope_table)
    _assert_parity(out, ref, "fused vs reference")

    # Also verify against the exact unfused production ops (ssmax_scaling_fused_q + bmm_out).
    q_unfused = q.clone()
    fq_unfused = torch.empty_like(fq)
    ssmax_scaling_fused_q(
        q_unfused,
        positions,
        s,
        b,
        q_unfused,
        fq_unfused[..., KV_LORA_RANK:],
        spec["rope"],
        rope_table=rope_table,
    )
    nope = ROPE_DIM if spec["rope"] else HEAD_DIM
    bmm_out(
        torch.transpose(q_unfused[..., :nope], 0, 1),
        k_b,
        torch.transpose(fq_unfused[..., :KV_LORA_RANK], 0, 1),
    )
    _assert_parity(out, fq_unfused, "fused vs ssmax_scaling_fused_q + bmm_out")


@pytest.mark.parametrize("pos_dtype", (torch.int32, torch.int64))
@pytest.mark.parametrize("rope", (True, False))
def test_rows_independent_and_positions_dtypes(pos_dtype: torch.dtype, rope: bool) -> None:
    """Padded rows with negative/out-of-range positions or NaNs never contaminate live rows."""
    spec = dict(
        s_range=(-0.08, 0.58),
        b_range=(0.9, 1.6),
        max_seq_len=4096,
        heads=16,
        tokens=20,
        rope=rope,
        apply_rope=rope,
    )
    q, k_b, positions, s, b, fq, rope_table = _build(spec, 99, pos_dtype=pos_dtype)
    live_fq = torch.empty((5, 16, LAT_DIM), dtype=torch.bfloat16, device="cuda")
    op(q[:5], k_b, positions[:5], s, b, live_fq, rope, rope_table=rope_table)
    q[5:] = float("nan")
    positions[5], positions[6], positions[7:] = -1, -7, 10**6
    op(q, k_b, positions, s, b, fq, rope, rope_table=rope_table)
    _assert_parity(fq[:5], live_fq, "live rows beside poisoned rows")


@pytest.mark.parametrize(
    "case",
    [
        "tokens_gt_128",
        "unsupported_heads",
        "wrong_kb_k",
        "overlap_q",
        "bad_rope_table",
    ],
)
def test_guard_refuses(case: str) -> None:
    spec = dict(
        s_range=(-0.08, 0.58),
        b_range=(0.9, 1.6),
        max_seq_len=4096,
        heads=16,
        tokens=8,
        rope=True,
        apply_rope=True,
    )
    q, k_b, positions, s, b, fq, rope_table = _build(spec, 17)
    if case == "tokens_gt_128":
        q = torch.zeros((132, 16, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
        positions = torch.zeros((132,), dtype=torch.int32, device="cuda")
        fq = torch.zeros((132, 16, LAT_DIM), dtype=torch.bfloat16, device="cuda")
    elif case == "unsupported_heads":
        q = torch.zeros((8, 32, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
        k_b = torch.zeros((32, ROPE_DIM, KV_LORA_RANK), dtype=torch.bfloat16, device="cuda")
        s = torch.zeros((32,), dtype=torch.bfloat16, device="cuda")
        b = torch.zeros((32,), dtype=torch.bfloat16, device="cuda")
        fq = torch.zeros((8, 32, LAT_DIM), dtype=torch.bfloat16, device="cuda")
    elif case == "wrong_kb_k":
        k_b = torch.zeros((16, HEAD_DIM, KV_LORA_RANK), dtype=torch.bfloat16, device="cuda")
    elif case == "overlap_q":
        q = fq[..., :HEAD_DIM]
    elif case == "bad_rope_table":
        rope_table = torch.zeros((64, 32), dtype=torch.float32, device="cuda")
    with validating(op):
        with pytest.raises(ValueError, match="ssmax_q_absorb_rope"):
            op(q, k_b, positions, s, b, fq, True, rope_table=rope_table)

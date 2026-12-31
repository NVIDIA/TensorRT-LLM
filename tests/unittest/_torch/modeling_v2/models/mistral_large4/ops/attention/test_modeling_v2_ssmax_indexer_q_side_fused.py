# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the ssmax_indexer_q_side_fused entry.

Every cell is gated bit for bit, codes and weights, against the entry's `reference` (SSMax
scaling followed by interleaved RoPE, UE8M0 FP8 quantization and head-weight folding). Nothing
is left to accumulation order, so the band is zero.
"""

import math
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_indexer_q_side_fused import (  # noqa: E501
    ssmax_indexer_q_side_fused as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "ssmax_indexer_q_side_fused requires a CUDA device"

HEADS, HEAD_DIM, ROPE_DIM = 32, 128, 64
WEIGHT_SCALE = HEAD_DIM**-0.5 * HEADS**-0.5
#: e4m3 NaN: the poison the code buffer starts from.
POISON = 0x7F
#: The NVFP4 checkpoint's `rope_parameters`: YaRN factor 2048 over an original 512 positions,
#: theta 1e4, beta_fast 32, beta_slow 1, and LeRoPE's per-frequency exp(alpha).
THETA, FACTOR, ORIGINAL_MAX, BETA_FAST, BETA_SLOW = 1.0e4, 2048.0, 512, 32.0, 1.0


def _yarn_table(positions: int, gen: torch.Generator) -> torch.Tensor:
    """The indexer table the targets build, `[positions, 64]` fp32 `[cos | sin]` rounded
    through bf16: YaRN frequencies, each scaled by a seeded LeRoPE exp(alpha)."""
    half = ROPE_DIM // 2
    pos_freqs = THETA ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float64) / ROPE_DIM)
    lerope = torch.exp(0.3 * torch.randn(half, generator=gen, dtype=torch.float64))
    extrapolation, interpolation = lerope / pos_freqs, lerope / (FACTOR * pos_freqs)

    def correction_dim(rotations: float) -> float:
        return (ROPE_DIM * math.log(ORIGINAL_MAX / (rotations * 2 * math.pi))) / (
            2 * math.log(THETA)
        )

    low = max(math.floor(correction_dim(BETA_FAST)), 0)
    high = min(math.ceil(correction_dim(BETA_SLOW)), ROPE_DIM - 1)
    ramp = ((torch.arange(half, dtype=torch.float64) - low) / (high - low)).clamp(0, 1)
    inv = interpolation * ramp + extrapolation * (1 - ramp)
    angles = torch.arange(positions, dtype=torch.float64)[:, None] * inv[None, :]
    table = torch.cat([angles.cos(), angles.sin()], dim=1).float()
    return table.to(torch.bfloat16).float().cuda().contiguous()


def _identity_table(positions: int) -> torch.Tensor:
    """A NoPE indexer layer's table: cos 1, sin 0 at every position."""
    return torch.cat([torch.ones(positions, 32), torch.zeros(positions, 32)], 1).cuda()


def _queries(shape, kind: str, g: torch.Generator) -> torch.Tensor:
    if kind == "normal":
        return (2 * torch.randn(shape, device="cuda", generator=g)).to(torch.bfloat16)
    exponent = torch.randint(-133, 127, shape, device="cuda", generator=g).float()
    mantissa = 1 + torch.rand(shape, device="cuda", generator=g)
    sign = 2 * torch.randint(0, 2, shape, device="cuda", generator=g).float() - 1
    return (sign * mantissa * torch.exp2(exponent)).to(torch.bfloat16)


def _build(spec, seed, table=None):
    """The call's nine arguments, both outputs poisoned. The head weights are the last 32
    columns of a bf16 `[T, 160]` buffer (`kw_bf16`, the targets' view) or a contiguous fp32
    copy (`fp32`); s and b hold the ranges' four corners on heads 0..3. `table`, when given,
    is the rope table instead of the spec's own."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    cpu = torch.Generator().manual_seed(seed)
    tokens, max_pos = spec["tokens"], spec["max_pos"]
    q = _queries((tokens, HEADS, HEAD_DIM), spec["q"], g)
    if spec["positions"] == "arange":
        cached = spec.get("cached", 0)
        assert cached + tokens <= max_pos or not cached, (cached, tokens, max_pos)
        pos = (cached + torch.arange(tokens, device="cuda")) % max_pos
    elif spec["positions"] == "tail":
        pos = max_pos - 1 - torch.randint(0, 64, (tokens,), generator=g, device="cuda")
    else:
        pos = torch.randint(0, max_pos, (tokens,), generator=g, device="cuda")
    s, b = (
        torch.empty(HEADS, device="cuda").uniform_(*spec[k], generator=g).bfloat16()
        for k in ("s_range", "b_range")
    )
    corners = [(sv, bv) for sv in spec["s_range"] for bv in spec["b_range"]]
    s[:4] = torch.tensor([c[0] for c in corners], device="cuda").bfloat16()
    b[:4] = torch.tensor([c[1] for c in corners], device="cuda").bfloat16()
    if table is None:
        table = _yarn_table(max_pos, cpu) if spec["table"] == "yarn" else _identity_table(max_pos)
    kw = torch.randn(tokens, HEAD_DIM + HEADS, generator=g, device="cuda").bfloat16()
    wq = kw[:, HEAD_DIM:] if spec["wq"] == "kw_bf16" else kw[:, HEAD_DIM:].float().contiguous()
    q_fp8 = torch.full((tokens, HEADS, HEAD_DIM), POISON, dtype=torch.uint8, device="cuda")
    weights = torch.full((tokens, HEADS), float("nan"), device="cuda")
    return [
        q, pos.to(torch.int32), s, b, table, wq, WEIGHT_SCALE,
        q_fp8.view(torch.float8_e4m3fn), weights,
    ]  # fmt: skip


def _calls(spec, seed):
    """The cell's calls' arguments: one call, or for a `position_sweep` (lo, hi) one call of
    `tokens` rows at each of lo, lo + tokens, ..., every call on fresh inputs over the cell's
    one table."""
    if "position_sweep" not in spec:
        yield _build(spec, seed)
        return
    lo, hi = spec["position_sweep"]
    rows = spec["tokens"]
    assert (hi - lo) % rows == 0 and hi <= spec["max_pos"], (lo, hi, rows)
    table = _build(dict(spec, tokens=1), seed)[4]
    for k in range((hi - lo) // rows):
        args = _build(spec, seed + 1 + k, table)
        args[1] = torch.arange(lo + k * rows, lo + (k + 1) * rows, dtype=torch.int32, device="cuda")
        yield args


def _compare(out, want, what: str) -> None:
    (q_fp8, weights), (want_fp8, want_weights) = out, want
    bad = q_fp8.view(torch.uint8) != want_fp8.view(torch.uint8)
    assert not bool(bad.any()), (
        f"{what}: {int(bad.sum())} of {bad.numel()} e4m3 codes differ; first at "
        f"{tuple(int(i) for i in bad.nonzero()[0])}"
    )
    wbad = weights.view(torch.int32) != want_weights.view(torch.int32)
    assert not bool(wbad.any()), f"{what}: {int(wbad.sum())} of {wbad.numel()} weights differ"


def _assert_replay_matches_eager(spec, seed) -> None:
    """Capture at this batch, replay on new inputs, and require an eager call's bytes."""
    static, fresh, eager = _build(spec, seed), _build(spec, seed + 1), _build(spec, seed + 1)
    op(*static)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        op(*static)
    torch.cuda.current_stream().wait_stream(stream)
    for i in (0, 1, 2, 3, 4, 5):
        static[i].copy_(fresh[i])
    static[7].view(torch.uint8).fill_(POISON)
    static[8].fill_(float("nan"))
    graph.replay()
    op(*eager)
    torch.cuda.synchronize()
    _compare((static[7], static[8]), (eager[7], eager[8]), "the replay against an eager call")


def _seed(cell) -> int:
    return zlib.crc32(cell.why.encode()) % 2**31


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    spec = cell.spec
    if spec.get("graph"):
        # Before arming: the guard reads the positions back to the host, which a capture
        # forbids.
        _assert_replay_matches_eager(spec, _seed(cell))
    certifying(op)
    for args in _calls(spec, _seed(cell)):
        q_before, wq_before = args[0].clone(), args[5].clone()
        out = op(*args)
        assert out[0] is args[7] and out[1] is args[8], "the op writes the caller's buffers"
        assert torch.equal(args[0], q_before) and torch.equal(args[5], wq_before), (
            "q and the head weights must not be written"
        )
        where = f"positions {int(args[1].min())}..{int(args[1].max())}"
        _compare(out, op.reference(*args), f"the reference at {where}")


def test_ssmax_and_rope_both_move_the_codes() -> None:
    """The gate sees the scaling and the table: without SSMax, or on the identity table, a
    rope layer's call answers differently in most rows."""
    spec = dict(op.CELLS[0].spec, tokens=64, graph=False)
    args = _build(spec, 61)
    out = op(*args)
    unscaled = list(args)
    unscaled[2] = torch.zeros_like(args[2])
    unscaled[3] = torch.ones_like(args[3])
    no_rope = list(args)
    no_rope[4] = _identity_table(spec["max_pos"])
    for name, wrong in (("no SSMax", unscaled), ("no rope", no_rope)):
        ref = op.reference(*wrong)
        moved = (out[0].view(torch.uint8) != ref[0].view(torch.uint8)).any(-1).float().mean()
        assert float(moved) > 0.5, f"{name}: only {float(moved):.2f} of the rows moved"


def test_a_fresh_launch_overwrites_every_row() -> None:
    spec = dict(op.CELLS[0].spec, tokens=5, graph=False)
    first, second = _build(spec, 31), _build(spec, 32)
    op(*first)
    op(*second[:7], first[7], first[8])
    _compare((first[7], first[8]), op.reference(*second), "the second call's inputs")


@pytest.mark.parametrize(
    "case, match",
    [
        ("int64 positions", "positions must be int32"),
        ("head weights with a strided head dim", "wq must be"),
        ("bf16 table", "cos_sin must be fp32"),
        ("s of 16 heads", "s must be"),
        ("a position past the table", "rope table"),
    ],
)
def test_guard_refuses(case, match) -> None:
    spec = dict(op.CELLS[0].spec, tokens=8, graph=False)
    args = _build(spec, 36)
    if case == "int64 positions":
        args[1] = args[1].long()
    elif case == "head weights with a strided head dim":
        args[5] = torch.zeros(8, HEADS, 2, device="cuda")[..., 0]
    elif case == "bf16 table":
        args[4] = args[4].bfloat16()
    elif case == "s of 16 heads":
        args[2] = args[2][:16]
    else:
        args[1][2] = args[4].shape[0]
    with validating(op):
        with pytest.raises(ValueError, match=match):
            op(*args)


def test_out_of_range_positions_clamped() -> None:
    spec = dict(op.CELLS[0].spec, tokens=4, graph=False)
    args = _build(spec, 99)
    max_pos = args[4].shape[0] - 1
    args[1] = torch.tensor([-5, 0, max_pos, max_pos + 128], dtype=torch.int32, device="cuda")
    out = op(*args)
    torch.cuda.synchronize()
    clamped = list(args)
    clamped[1] = args[1].clamp(0, max_pos)
    _compare(out, op.reference(*clamped), "clamped out-of-range positions")


def test_single_row_identity_table_broadcasts_across_positions() -> None:
    spec = dict(op.CELLS[0].spec, tokens=32, graph=False, table="identity")
    args = _build(spec, 101)
    full_ref = op.reference(*args)
    broadcast_args = list(args)
    broadcast_args[4] = args[4][:1].contiguous()
    with validating(op):
        out = op(*broadcast_args)
    _compare(out, full_ref, "1-row broadcast identity table")


@pytest.mark.parametrize("use_pdl", [False, True])
def test_use_pdl_forwarded_to_is_valid_and_call(use_pdl: bool) -> None:
    spec = dict(op.CELLS[0].spec, tokens=8, graph=False)
    args = _build(spec, 107 + int(use_pdl))
    with validating(op):
        out = op(*args, use_pdl=use_pdl)
    _compare(out, op.reference(*args, use_pdl=use_pdl), f"use_pdl={use_pdl}")

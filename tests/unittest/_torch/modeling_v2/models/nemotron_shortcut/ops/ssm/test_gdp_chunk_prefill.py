# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the chunked GDP prefill recurrence against the FP32 recurrence, one substep at a time.

Each cell's tokens are packed as `_prefill` packs them, with log decays that range over the
heads from a memory of about a thousand tokens to a few tokens, so that the BF16 roundings of
the chunked form (see the op's note) build up in the state as they do in long prompts. The
gate weights are the BF16 sigmoid of BF16 values, as the model computes them; one cell keeps
FP32 weights. Those cells are held to a measured band. One cell resumes a state that a key's
projection cancels, which the band does not cover, and is held to the bound its BF16 rounding
gives.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import pytest
import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp import gdp_recurrent
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_chunk_prefill import (
    MIN_LOG_GATE,
    RECURRENT_ROWS,
    gdp_chunk_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_pack import gdp_pack

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the chunked GDP prefill is certified on SM90",
)

#: The band of the chunked form against the FP32 recurrence, measured rather than derived: the
#: chunked form's roundings build up with the chunks, so no bound short of the inputs' magnitude
#: holds for every input, and a cancelling input can leave it (see `_cancelling_bounds`). The
#: chunked form rounds q, k, the inverse triangular factor, the WY factors, each chunk's
#: starting state and new values to BF16 (2**-8 relative each) and sums in FP32; the recurrence
#: rounds only its BF16 output.
#: With these inputs, over the cells cut to at most 4096 tokens and 3 heads, at the fixed
#: launch configurations and at other block shapes (Triton interpreter with exact BF16
#: products, so only the summation order differs from SM90), the chunked form's largest output
#: error was 1.5e-3, a fifth of the elementwise band, at a relative RMS of 5.5e-3; its largest
#: state error was 1.2e-2, two fifths of the band, at a relative RMS of 4.4e-3. The error does
#: not grow from 2048 to 4096 tokens. The RMS bounds are about 2.3 times the measured values.
#: The measurement took FP32 gate weights, as one cell still does.
OUTPUT_RTOL, OUTPUT_ATOL, OUTPUT_RMS = 0.015625, 0.0078125, 0.0125
#: The band of the final states in the measurement above.
STATE_RTOL, STATE_ATOL, STATE_RMS = 0.015625, 0.03125, 0.01


def _why(cell: Cell) -> str:
    return cell.why


def _cancelling_case(cell: Cell, device: str) -> tuple:
    """A resumed state whose entry (0, 0) of every head, 128.25, the first substep's unit key
    projects away (gate weights 1, no values, no decay), and a unit query in the last token,
    which reads that entry in the next chunk. The recurrence clears it, to within the epsilon of
    its L2 norm; the chunked form projects its BF16 copy, 128, and keeps 0.25. Entry (1, 1), 3,
    lies off the key and stays."""
    lengths, heads = cell.spec["lengths"], cell.spec["heads"]
    m, dk, dv = cell.spec["m"], cell.spec["dk"], cell.spec["dv"]
    tokens = sum(lengths)
    q = torch.zeros(tokens, heads, dk, device=device)
    k = torch.zeros(tokens, m, heads, dk, device=device)
    q[-1, :, 0], k[0, 0, :, 0] = 1.0, 1.0
    v = torch.zeros(tokens, m, heads, dv, device=device)
    state = torch.zeros(1, heads, dv, dk, device=device)
    state[0, :, 0, 0], state[0, :, 1, 1] = 128.25, 3.0
    log_decay = torch.zeros(tokens, heads, device=device)
    beta = torch.ones(tokens, m, heads, device=device)
    rows = (q.bfloat16(), k.bfloat16(), v.bfloat16(), log_decay, beta)
    packed = (x.unsqueeze(0) for x in gdp_pack.reference(*rows))
    bounds = torch.tensor([0, tokens * m], device=device)
    return (*packed, dk**-0.5, state, torch.zeros(1, dtype=torch.int64, device=device), bounds)


def _cancelling_bounds(values: torch.Tensor, state: torch.Tensor, scale: float) -> tuple:
    """The bounds of a cancelling cell's final-state and output errors.

    The WY projection of a chunk removes the state's component along the chunk's keys from a
    BF16 copy of the chunk's starting state, which differs from it by at most 2**-8 of its
    magnitude. K^T W has norm at most 2, so each chunk adds at most 2 * 2**-8 of the state's
    norm to the final state, and an output also reads its chunk's BF16 state, 2**-8 more, at
    `scale` times a unit query. The state's norm stays below that of the initial state plus the
    norms of the value rows. With unit keys, unit gate weights and no values, the other roundings,
    the epsilon of the L2 norm among them, move the result far less.
    """
    chunks = -(-values.shape[1] // 64)
    norm = float(state.double().norm(dim=(-2, -1)).max())
    norm += float(values.double().norm(dim=-1).sum(dim=1).max())
    return 2 * chunks * 2.0**-8 * norm, scale * (2 * chunks + 1) * 2.0**-8 * norm


def _case(cell: Cell, device: str) -> tuple:
    """`(q, k, v, g, beta, scale, state, slots, cu_seqlens)` as `_prefill` passes them."""
    if cell.spec.get("kind") == "cancelling":
        return _cancelling_case(cell, device)
    lengths, heads = cell.spec["lengths"], cell.spec["heads"]
    m, dk, dv = cell.spec["m"], cell.spec["dk"], cell.spec["dv"]
    tokens, requests = sum(lengths), len(lengths)
    gen = torch.Generator(device=device).manual_seed(cell.seed_base())

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device=device, generator=gen)

    q, k = randn(tokens, heads, dk).bfloat16(), randn(tokens, m, heads, dk).bfloat16()
    v = randn(tokens, m, heads, dv).bfloat16()
    # Per-head decay rates from 1e-3 (long memory) to 10, the largest generated rate. Each log
    # gate is then clamped at -20, the clamp of the family's configurations (`MIN_LOG_GATE`).
    rate = torch.logspace(-3, 1, heads, device=device)
    log_decay = (-F.softplus(randn(tokens, heads)) * rate).clamp_min(-20.0)
    # The model's gate weights: the sigmoid of a BF16 projection, in BF16, which the pack widens
    # to FP32. A cell of `gates="fp32"` takes the sigmoid in FP32.
    weights = randn(tokens, m, heads)
    beta = weights.sigmoid() if cell.spec.get("gates") == "fp32" else weights.bfloat16().sigmoid()
    rows = len(lengths) + 2 if cell.spec.get("permuted") else requests
    state = randn(rows, heads, dv, dk) * 0.5
    if cell.spec.get("permuted"):
        slots = torch.randperm(rows, device=device, generator=gen)[:requests]
    else:
        slots = torch.arange(requests, device=device)
    for request, resumed in enumerate(cell.spec["resumed"]):
        if not resumed:
            state[slots[request]] = 0
    queries, keys, values, gates, betas = gdp_pack.reference(q, k, v, log_decay, beta)
    bounds = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=device) * m
    packed = (x.unsqueeze(0) for x in (queries, keys, values, gates, betas))
    return (*packed, dk**-0.5, state, slots, bounds)


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The bits of a 16- or 32-bit tensor, as integers."""
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _assert_close(
    actual: torch.Tensor, expected: torch.Tensor, rtol: float, atol: float, rms: float
) -> None:
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.float(), expected.float(), rtol=rtol, atol=atol)
    err = (actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-30)
    assert err <= rms, f"relative RMS error {err:.3e} exceeds {rms}"


@requires_sm90
@pytest.mark.parametrize(
    "cell",
    # The FP32 reference runs one substep at a time, so the cells of 2048 tokens or more run
    # post-merge; the smaller cells cover chunk boundaries, substep phases and resumed slots.
    [
        pytest.param(c, marks=pytest.mark.post_merge) if c.spec.get("large") else c
        for c in gdp_chunk_prefill.CELLS
    ],
    ids=_why,
)
def test_gdp_chunk_prefill_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    *args, state, slots, bounds = _case(cell, "cuda")
    m = cell.spec["m"]
    certifying(gdp_chunk_prefill)
    expected_state = state.clone()
    expected = gdp_chunk_prefill.reference(*args, expected_state, slots, bounds)
    actual_state = state.clone()
    actual = gdp_chunk_prefill(*args, actual_state, slots, bounds)
    # The op and the reference return the values' shape, dtype and device.
    v = args[2]
    for out in (actual, expected):
        assert (out.shape, out.dtype, out.device) == (v.shape, v.dtype, v.device), out.dtype
    if args[0].shape[1] <= RECURRENT_ROWS:
        recurrent_state = state.clone()
        assert torch.equal(
            _bits(actual), _bits(gdp_recurrent(*args, recurrent_state, slots, bounds))
        )
        assert torch.equal(_bits(actual_state), _bits(recurrent_state))
    # Only the last substep of a token reads its query; the others output zeros.
    kept = actual.unflatten(1, (-1, m))
    assert torch.count_nonzero(kept[:, :, :-1]) == 0
    outputs = (kept[:, :, -1], expected.unflatten(1, (-1, m))[:, :, -1])
    states = (actual_state[slots], expected_state[slots])
    if cell.spec.get("kind") == "cancelling":
        state_bound, output_bound = _cancelling_bounds(args[2], state[slots], args[5])
        assert torch.isfinite(actual).all() and torch.isfinite(actual_state).all()
        assert float((states[0] - states[1]).abs().max()) <= state_bound
        assert float((outputs[0].float() - outputs[1].float()).abs().max()) <= output_bound
    else:
        _assert_close(*outputs, OUTPUT_RTOL, OUTPUT_ATOL, OUTPUT_RMS)
        _assert_close(*states, STATE_RTOL, STATE_ATOL, STATE_RMS)
    untouched = torch.ones(state.shape[0], dtype=torch.bool, device="cuda")
    untouched[slots] = False
    assert torch.equal(_bits(actual_state[untouched]), _bits(state[untouched]))
    # A second launch on the same inputs writes the same bits as the first launch of the test,
    # which can be the first of the process for these head counts.
    again_state = state.clone()
    assert torch.equal(_bits(gdp_chunk_prefill(*args, again_state, slots, bounds)), _bits(actual))
    assert torch.equal(_bits(again_state), _bits(actual_state))
    # So does a launch after a step of other lengths, on copies of the inputs in new memory.
    spec = {key: value for key, value in cell.spec.items() if key != "kind"}
    other = dataclasses.replace(cell, spec=dict(spec, lengths=(37, 5), resumed=(True, False)))
    gdp_chunk_prefill(*_case(other, "cuda"))
    moved = [x.clone() if isinstance(x, torch.Tensor) else x for x in args]
    moved_state = state.clone()
    moved_out = gdp_chunk_prefill(*moved, moved_state, slots.clone(), bounds.clone())
    assert torch.equal(_bits(moved_out), _bits(actual))
    assert torch.equal(_bits(moved_state), _bits(actual_state))


@requires_sm90
@pytest.mark.post_merge
@pytest.mark.parametrize(
    "cell", [c for c in gdp_chunk_prefill.CELLS if sum(c.spec["lengths"]) >= 2048], ids=_why
)
def test_gdp_chunk_prefill_reruns_keep_their_bits(cell: Cell) -> None:
    """Many launches on the same inputs write the same bits. Steps of thousands of rows fill the
    GPU with programs, and a launch whose programs race on shared memory writes other bits in a
    few of them on some of its reruns, not on every one."""
    *args, state, slots, bounds = _case(cell, "cuda")
    first_state = state.clone()
    first = gdp_chunk_prefill(*args, first_state, slots, bounds)
    for _ in range(12):
        rerun_state = state.clone()
        assert torch.equal(
            _bits(gdp_chunk_prefill(*args, rerun_state, slots, bounds)), _bits(first)
        )
        assert torch.equal(_bits(rerun_state), _bits(first_state))


@pytest.mark.cpu_only
def test_gdp_chunk_prefill_rejects_a_missing_state_row() -> None:
    """The chunked form writes every sequence's final state, so a slot of -1 would write before
    the state buffer."""
    *args, state, slots, bounds = _case(gdp_chunk_prefill.CELLS[2], "cpu")
    gdp_chunk_prefill.is_valid(*args, state, slots, bounds)
    with pytest.raises(AssertionError, match="state row"):
        gdp_chunk_prefill.is_valid(*args, state, torch.tensor([0, -1]), bounds)


@pytest.mark.cpu_only
def test_gdp_chunk_prefill_rejects_slots_and_bounds_it_would_misread() -> None:
    """The kernels read the slots and the bounds as packed vectors by sequence index. A strided
    view whose hidden entry is -1 would write before the state buffer, a slot past the buffer
    would write after it, a repeated slot would race, and decreasing bounds would give a
    sequence a negative length. The kernels read the stored bits, so a lazily negated view of
    the slots would address the state before its first row. They read every tensor on the
    device of the launch."""
    *args, state, slots, bounds = _case(gdp_chunk_prefill.CELLS[2], "cpu")
    with pytest.raises(AssertionError, match="no negated or conjugated view"):
        gdp_chunk_prefill.is_valid(*args, state, torch._neg_view(-slots), bounds)
    strided = torch.tensor([0, -1, 1])[::2]
    assert strided.tolist() == [0, 1]
    with pytest.raises(AssertionError, match="contiguous"):
        gdp_chunk_prefill.is_valid(*args, state, strided, bounds)
    with pytest.raises(AssertionError, match="state row"):
        gdp_chunk_prefill.is_valid(*args, state, torch.tensor([0, state.shape[0]]), bounds)
    with pytest.raises(AssertionError, match="one state row"):
        gdp_chunk_prefill.is_valid(*args, state, torch.tensor([1, 1]), bounds)
    with pytest.raises(AssertionError, match="contiguous"):
        gdp_chunk_prefill.is_valid(*args, state, slots, torch.stack((bounds, bounds), 1)[:, 0])
    with pytest.raises(AssertionError, match="do not decrease"):
        gdp_chunk_prefill.is_valid(*args, state, slots, bounds + torch.tensor([0, 40, 0]))
    with pytest.raises(AssertionError, match="state row per slot"):
        gdp_chunk_prefill.is_valid(*args, state[:, :-1].contiguous(), slots, bounds)
    # A [1, rows, heads] value tensor matches k in its first three dimensions.
    flat_v = (*args[:2], args[2][..., 0].contiguous(), *args[3:])
    with pytest.raises(AssertionError, match=r"\[1, rows, heads, width\]"):
        gdp_chunk_prefill.is_valid(*flat_v, state, slots, bounds)
    # The chunk kernels read v, g and beta with the rows and heads of k, and the gates packed.
    q, k, v, g, beta, scale = args
    with pytest.raises(AssertionError, match="rows and heads of k"):
        gdp_chunk_prefill.is_valid(q, k, v, g[:, :-1], beta[:, :-1], scale, state, slots, bounds)
    strided = torch.stack((g, g), -1)[..., 0]
    with pytest.raises(AssertionError, match="packed gates"):
        gdp_chunk_prefill.is_valid(q, k, v, strided, beta, scale, state, slots, bounds)
    # The recurrent kernel would multiply an int32 slot by the state row size in 32 bits.
    with pytest.raises(AssertionError, match="int64"):
        gdp_chunk_prefill.is_valid(*args, state, slots.int(), bounds)
    # The kernels read every tensor on the device of the launch; meta slots stand for slots on
    # another device.
    with pytest.raises(AssertionError, match="on one device"):
        gdp_chunk_prefill.is_valid(*args, state, slots.to("meta"), bounds)
    # A state whose bytes hold the gates would change gates still to be read.
    shared = torch.zeros(state.numel() + args[3].numel())
    over_gates = shared[: state.numel()].view(state.shape)
    gates = shared[state.numel() - 8 : state.numel() - 8 + args[3].numel()].view(args[3].shape)
    with pytest.raises(AssertionError, match="no byte with an input"):
        gdp_chunk_prefill.is_valid(*args[:3], gates, *args[4:], over_gates, slots, bounds)
    # Every int32 difference of these bounds wraps around to a positive value.
    wrapped = torch.tensor([0, 1073741824, -1073741952, 66], dtype=torch.int32)
    with pytest.raises(AssertionError, match="do not decrease"):
        gdp_chunk_prefill.is_valid(*args, state, torch.tensor([0, 1, 0]), wrapped)


@pytest.mark.cpu_only
def test_gdp_chunk_prefill_rejects_steps_outside_the_chunked_form() -> None:
    """The chunked form clamps the decay between two substeps of a chunk at 1 and takes it from
    FP32 sums of the log gates, so past `RECURRENT_ROWS` rows it takes finite gates in
    [`MIN_LOG_GATE`, 0]; the recurrent form takes any gate. For repeated keys, gate weights of
    10 and -10 grow the inverse triangular factor like powers of 9 and 11, past FP32 within one
    chunk, and a scale that is not finite makes the outputs NaN or infinite. The chunked form
    rounds each chunk's starting state to BF16, where the FP32 maximum is infinite. Its dense
    products carry a key that is not finite to the earlier rows of its chunk. A head geometry
    outside the checkpoint's puts the recurrent kernel's 32-bit head offset past 2**31."""
    *args, state, slots, bounds = _case(gdp_chunk_prefill.CELLS[2], "cpu")
    gdp_chunk_prefill.is_valid(*args, state, slots, bounds)
    for wrong in (0.5, MIN_LOG_GATE - 0.5, float("-inf"), float("nan")):
        gates = args[3].clone()
        gates[0, 0, 0] = wrong
        with pytest.raises(AssertionError, match="at least -20 and at most 0"):
            gdp_chunk_prefill.is_valid(*args[:3], gates, *args[4:], state, slots, bounds)
    floor = args[3].clone()
    floor[0, 0, 0] = MIN_LOG_GATE
    gdp_chunk_prefill.is_valid(*args[:3], floor, *args[4:], state, slots, bounds)
    *short, short_state, short_slots, short_bounds = _case(gdp_chunk_prefill.CELLS[0], "cpu")
    assert short[0].shape[1] <= RECURRENT_ROWS
    short[3] = short[3].clone()
    short[3][0, 0, :2] = torch.tensor([0.5, float("-inf")])
    gdp_chunk_prefill.is_valid(*short, short_state, short_slots, short_bounds)

    for wrong in (10.0, -10.0, float("nan")):
        weights = args[4].clone()
        weights[0, 0, 0] = wrong
        with pytest.raises(AssertionError, match=r"finite and in \[0, 1\]"):
            gdp_chunk_prefill.is_valid(*args[:4], weights, *args[5:], state, slots, bounds)
    edges = args[4].clone()
    edges[0, 0, :2] = torch.tensor([0.0, 1.0])
    gdp_chunk_prefill.is_valid(*args[:4], edges, *args[5:], state, slots, bounds)
    for scale in (float("nan"), float("inf")):
        with pytest.raises(AssertionError, match="scale is finite and positive"):
            gdp_chunk_prefill.is_valid(*args[:5], scale, state, slots, bounds)
    # 66 substep rows of zero queries, keys, values and log gates at a gate weight of 0.5: the
    # recurrence keeps an initial state entry of the FP32 maximum and outputs zeros, while the
    # chunked form rounds it to an infinite BF16 value whose products with zero weights are NaN.
    zeros = dict(dtype=torch.bfloat16)
    keys, values = torch.zeros(1, 66, 1, 128, **zeros), torch.zeros(1, 66, 1, 64, **zeros)
    step = (keys, keys, values, torch.zeros(1, 66, 1), torch.full((1, 66, 1), 0.5), 128**-0.5)
    pool = torch.zeros(1, 1, 64, 128)
    one, rows66 = torch.zeros(1, dtype=torch.int64), torch.tensor([0, 66])
    pool[0, 0, 0, 0] = 2.0**64
    gdp_chunk_prefill.is_valid(*step, pool, one, rows66)
    pool[0, 0, 0, 0] = torch.finfo(torch.float32).max
    with pytest.raises(AssertionError, match=r"at most 2\*\*64 in magnitude"):
        gdp_chunk_prefill.is_valid(*step, pool, one, rows66)
    # The output kernel scales an output's terms from earlier chunks and from its own chunk
    # apart: at a scale of 2**120, a state entry of 2**16 that the third substep's key and query
    # both read gives 2**136 - 2**136, past FP32 before the terms cancel. The model's scale is
    # 128**-0.5.
    unit = keys.clone()
    unit[0, 2, 0, 0] = 8.0
    cancel = (unit, unit, values, torch.zeros(1, 66, 1), torch.ones(1, 66, 1))
    pool[0, 0, 0, 0] = 2.0**16
    gdp_chunk_prefill.is_valid(*cancel, 128**-0.5, pool, one, rows66)
    with pytest.raises(AssertionError, match="scale of at most 1"):
        gdp_chunk_prefill.is_valid(*cancel, 2.0**120, pool, one, rows66)
    # The WY factors multiply the inverse triangular factor by every key of the chunk, and a
    # structural zero times NaN is NaN. A NaN key at row 60 would make rows 0 to 59 output NaN,
    # which the recurrence computes finite.
    poisoned = unit.clone()
    poisoned[0, 60, 0, 0] = float("nan")
    with pytest.raises(AssertionError, match="finite queries and keys"):
        gdp_chunk_prefill.is_valid(unit, poisoned, *cancel[2:], 128**-0.5, pool, one, rows66)
    # 33 heads of [262144, 256] states would put head 32 of the recurrent kernel at 2**31. The
    # geometry check reads shapes before any value, so meta tensors stand for such a step.
    meta = dict(dtype=torch.bfloat16, device="meta")
    x = torch.empty(1, 1, 33, 256, **meta)
    values = torch.empty(1, 1, 33, 262144, **meta)
    gates = torch.empty(1, 1, 33, device="meta")
    pool = torch.empty(1, 33, 262144, 256, device="meta")
    with pytest.raises(AssertionError, match="1 to 40 heads of 128-wide keys"):
        gdp_chunk_prefill.is_valid(
            x, x, values, gates, gates, 1.0, pool, torch.arange(1), torch.tensor([0, 1])
        )

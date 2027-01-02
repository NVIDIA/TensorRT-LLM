# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the ssm/kda_mtp_decode operation of the glm5_next FP8 target.

Inputs as the KDA layer hands them over in a verify step: x_q / x_k / x_v column sections of the fused
``[q | k | v]`` projection's packed rows (1 + num_spec per request), the forget and output gates the two halves of
the batched ``[f_b; g_b]`` GEMM's output, beta the H-wide tail of the ``[f_a | g_a | b]`` projection's rows. Every
pool (state, replay conv caches, k / g / v / beta caches) is a view into wider per-slot records, as the hybrid
cache manager lays them out, and the accepted-draft counts are the first int32 of a 16-byte per-slot record. The
replay caches hold what a previous verify would have left: unit-norm keys, log-decays in (lower_bound, 0), SiLU
values and sigmoid betas. A cell with a ``replay_pool`` keeps the replay caches and the accepted counts in a pool
of their own, smaller than the state pool, as the KV cache manager V2 does, and passes each request's replay slot.
The reference is fp32 torch, token by token.
"""

import math
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.ssm.kda_mtp_decode import (  # noqa: E501
    kda_mtp_decode as op,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.ssm.kda_mtp_decode import (  # noqa: E501
    kda_mtp_decode_gated as gated_op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import (  # noqa: E402,F401 -- fixture by name
    assert_within_ulp,
    certifying,
    validating,
)

pytestmark = pytest.mark.skipif(
    get_sm_version() not in (100, 103), reason="certified on sm_100 and sm_103"
)

#: GLM-5.3-Flash's KDA at TP4: 64 heads over 4 ranks, K = V = 128, conv width 4 (a 3-tap window).
HEADS, HEAD_DIM, WINDOW = 16, 128, 3
DIM = HEADS * HEAD_DIM
#: gate_lower_bound, the q scale K ** -0.5 and rms_norm_eps (the output norm's epsilon).
LOWER_BOUND, SCALE, ONORM_EPS = -5.0, HEAD_DIM**-0.5, 1e-5
#: The [f_a | g_a | b] projection's row width at TP4: beta is its last HEADS columns.
BFA_WIDTH = 2 * HEAD_DIM + HEADS
#: Elements past each slot's row in its record (the other layers' rows in the real manager).
SLOT_PAD = 1024
STATE_ROW = HEADS * HEAD_DIM * HEAD_DIM
#: The committed fp32 state's band, as a fraction of the used rows' largest entry (see the cells test).
STATE_BAND = 1e-4

# The TP4 target verifies one committed token followed by three or four drafts.
# Exercise both the committed state and the pending prefix carried across rounds.
CELLS: tuple[Cell, ...] = op.CELLS + (
    Cell(
        why="MTP-4 verify with no, partial and full acceptance on an fp32 pool",
        spec=dict(batch=3, num_spec=4, pending=(0, 2, 4), state_dtype=torch.float32, pool=8),
    ),
    Cell(
        why="MTP-3 verify of 1 request, 2 drafts pending, bf16 pool: the cluster-pair kernel",
        spec=dict(batch=1, num_spec=3, pending=(2,), state_dtype=torch.bfloat16, pool=8),
    ),
    Cell(
        why="MTP-3 verify of 8 requests, 0..3 drafts pending, bf16 pool: one CTA per (head, request)",
        spec=dict(
            batch=8,
            num_spec=3,
            pending=(0, 1, 2, 3, 3, 2, 1, 0),
            state_dtype=torch.bfloat16,
            pool=12,
        ),
    ),
    Cell(
        why="MTP-3 verify of 64 requests, 0..3 drafts pending, bf16 pool: the two-CTA-per-SM kernel",
        spec=dict(
            batch=64,
            num_spec=3,
            pending=tuple(n % 4 for n in range(64)),
            state_dtype=torch.bfloat16,
            pool=72,
        ),
    ),
    Cell(
        why="MTP-3 verify of 8 requests on an fp32 pool (mamba_ssm_cache_dtype float32)",
        spec=dict(
            batch=8,
            num_spec=3,
            pending=(3, 0, 2, 1, 1, 3, 0, 2),
            state_dtype=torch.float32,
            pool=12,
        ),
    ),
    Cell(
        why="MTP-3 verify of 1 request, all three drafts pending, fp32 pool: the longest replay of the target kernel",
        spec=dict(batch=1, num_spec=3, pending=(3,), state_dtype=torch.float32, pool=4),
    ),
    Cell(
        why="MTP-2 verify of 5 requests, 0..2 drafts pending, fp32 pool",
        spec=dict(batch=5, num_spec=2, pending=(0, 1, 2, 2, 1), state_dtype=torch.float32, pool=8),
    ),
    Cell(
        why="MTP-3 verify of 28 requests on an fp32 pool: two CTAs per SM",
        spec=dict(
            batch=28,
            num_spec=3,
            pending=tuple(n % 4 for n in range(28)),
            state_dtype=torch.float32,
            pool=32,
        ),
    ),
)


def _heads(cols: torch.Tensor) -> torch.Tensor:
    """``[T, H * 128]`` columns as the op's ``[1, T, H, 128]`` view (the row stride kept)."""
    return cols.unflatten(-1, (HEADS, HEAD_DIM)).unsqueeze(0)


def _records(pool: int, width: int, dtype: torch.dtype, values: torch.Tensor) -> torch.Tensor:
    """A ``[pool, width + SLOT_PAD]`` record buffer whose first ``width`` columns hold ``values``."""
    record = torch.full((pool, width + SLOT_PAD), 7.0, dtype=dtype, device="cuda")
    record[:, :width] = values.reshape(pool, width).to(dtype)
    return record


def _build(spec: dict, seed: int):
    """``(records, slots, replay, args)``: the per-slot record buffers (the state pool's at index 3, the replay
    pool's elsewhere), the batch's state slots, its replay slots (the state slots without a ``replay_pool``) and
    the op's arguments."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    batch, num_spec, pool = spec["batch"], spec["num_spec"], spec["pool"]
    replay_pool = spec.get("replay_pool", pool)
    tokens = batch * (1 + num_spec)
    cols = WINDOW + num_spec

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, generator=gen, device="cuda") * scale

    qkv = rnd(tokens, 3 * DIM).to(torch.bfloat16)
    gates = rnd(2, tokens, DIM).to(torch.bfloat16)
    bfa = rnd(tokens, BFA_WIDTH).to(torch.bfloat16)
    taps = (
        rnd(3, DIM, WINDOW + 1, scale=0.3).to(torch.bfloat16).float()
    )  # checkpoint bf16 taps, held fp32
    a_log = torch.empty(HEADS, device="cuda").uniform_(1, 16, generator=gen).log()
    dt_bias = torch.empty(DIM, device="cuda").uniform_(
        math.log(1e-3), math.log(1e-1), generator=gen
    )
    onorm_weight = 1 + 0.1 * rnd(HEAD_DIM)

    conv_records = [
        _records(replay_pool, cols * DIM, torch.bfloat16, rnd(replay_pool, cols, DIM, scale=0.5))
        for _ in range(3)
    ]
    convs = [r[:, : cols * DIM].view(replay_pool, cols, DIM).transpose(1, 2) for r in conv_records]
    state_record = _records(pool, STATE_ROW, spec["state_dtype"], rnd(pool, STATE_ROW, scale=0.05))
    state = state_record[:, :STATE_ROW].view(pool, HEADS, HEAD_DIM, HEAD_DIM)
    keys = rnd(replay_pool, num_spec, HEADS, HEAD_DIM)
    keys = keys / keys.norm(dim=-1, keepdim=True)
    cache_values = (
        (keys, torch.bfloat16, DIM),
        (LOWER_BOUND * torch.sigmoid(rnd(replay_pool, num_spec, DIM)), torch.float32, DIM),
        (torch.nn.functional.silu(rnd(replay_pool, num_spec, DIM)), torch.bfloat16, DIM),
        (torch.sigmoid(rnd(replay_pool, num_spec, HEADS)), torch.bfloat16, HEADS),
    )
    cache_records = [
        _records(replay_pool, num_spec * width, dtype, values)
        for values, dtype, width in cache_values
    ]
    caches = [
        r[:, : num_spec * width].view(replay_pool, num_spec, width)
        for r, (_, _, width) in zip(cache_records, cache_values)
    ]
    count_record = torch.zeros(replay_pool, 4, dtype=torch.int32, device="cuda")
    num_accepted = count_record[:, 0]
    slots = torch.randperm(pool, generator=gen, device="cuda")[:batch].to(torch.int32)
    replay = (
        torch.randperm(replay_pool, generator=gen, device="cuda")[:batch].to(torch.int32)
        if "replay_pool" in spec
        else None
    )
    replay_rows = (slots if replay is None else replay).long()
    num_accepted[replay_rows] = torch.tensor(spec["pending"], dtype=torch.int32, device="cuda")
    args = (
        _heads(qkv[:, :DIM]),
        _heads(qkv[:, DIM : 2 * DIM]),
        _heads(qkv[:, 2 * DIM :]),
        *(taps[i].contiguous() for i in range(3)),
        *convs,
        _heads(gates[0]),
        bfa[:, 2 * HEAD_DIM :].unsqueeze(0),
        a_log,
        dt_bias,
        state,
        *caches,
        slots,
        num_accepted,
        num_spec,
        LOWER_BOUND,
        SCALE,
        _heads(gates[1]),
        onorm_weight,
        ONORM_EPS,
        replay,
    )
    records = [*conv_records, state_record, *cache_records, count_record]
    return records, slots, (slots if replay is None else replay), args


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 -- pytest resolves the fixture by this name
    """The output, the committed state, the conv windows and the replay caches against the fp32 reference;
    unused slots, record padding and the accepted counts untouched.

    Tolerances. The recurrence runs on tensor cores in 3xTF32 (the target's kernel within about 5e-7 of fp32, the
    shared kernels within about 5e-5); gates, SiLU, norms and sigmoids use fast exp / rcp / rsqrt (about 1e-6
    relative). The output is the gated RMS norm of the raw
    output, which the kernel first rounds to bf16 (2^-9 relative, carried through the norm), then rounded once
    to bf16 on both sides: at most 1.25 bf16 ulps apart, i.e. 2.5 units of 2^-8 of a head row's largest
    magnitude; ``element_ulp=4`` leaves 1.5 units for the rest, and the relative RMS of the three roundings is
    about 0.7 of 2^-8 (``rms_ulp=1.5``). The committed state: an fp32 pool within 1e-4 of the used rows'
    largest entry (twice the shared kernels' error); a bf16 pool is rounded to nearest on both sides from values
    that close, so entries differ by at most one bf16 ulp (``rtol`` 2^-7) plus that fp32 band. The replay k / v
    / beta caches are bf16 roundings of values within about 1e-6 relative, so at most one ulp apart
    (``rtol`` 2^-7, ``atol`` 1e-5 for entries near zero); the fp32 log-decay cache is ``lower_bound`` times an
    approximate sigmoid, within about 5e-6 absolute (``atol`` 1e-5). The conv caches are raw-input copies: bit
    equality.
    """
    certifying(op)
    records, slots, replay, args = _build(cell.spec, zlib.crc32(cell.why.encode()) % 2**31)
    before = [r.clone() for r in records]
    x_v, state = args[2], args[13]
    want = op.reference(*args)
    out = op(*args)
    assert out.shape == x_v.shape and out.dtype == torch.bfloat16 and out.is_contiguous()
    assert_within_ulp(
        out.reshape(-1, HEAD_DIM), want[0].reshape(-1, HEAD_DIM), element_ulp=4, rms_ulp=1.5
    )
    rows = slots.long()
    got_state, want_state = state[rows].float(), want[1][rows].float()
    fp32_band = STATE_BAND * want_state.abs().max().item()
    if state.dtype == torch.float32:
        torch.testing.assert_close(got_state, want_state, rtol=0.0, atol=fp32_band)
    else:
        torch.testing.assert_close(got_state, want_state, rtol=2.0**-7, atol=fp32_band)
    for got, expected in zip(args[6:9], want[2:5]):
        assert torch.equal(got, expected), "the conv caches are raw-input copies"
    k_cache, g_cache, v_cache, beta_cache = args[14:18]
    for got, expected in ((k_cache, want[5]), (v_cache, want[7]), (beta_cache, want[8])):
        torch.testing.assert_close(got.float(), expected.float(), rtol=2.0**-7, atol=1e-5)
    torch.testing.assert_close(g_cache, want[6], rtol=0.0, atol=1e-5)
    for index, (record, old) in enumerate(zip(records, before)):
        used = (slots if index == 3 else replay).tolist()
        untouched = [s for s in range(record.shape[0]) if s not in used]
        assert torch.equal(record[untouched], old[untouched]), "the op wrote an unused slot"
    padding = [r.shape[1] - SLOT_PAD for r in records[:-1]]
    for record, old, width in zip(records, before, padding):
        assert torch.equal(record[:, width:], old[:, width:]), "the op wrote past a slot's row"
    assert torch.equal(records[-1], before[-1]), (
        "the accepted counts are the runtime's, not the op's"
    )


def test_guard_refuses_a_count_past_num_spec() -> None:
    """A count above num_spec is clamped by the kernel: the request silently replays fewer drafts than the
    runtime accepted."""
    _, slots, _, args = _build(
        dict(batch=2, num_spec=3, pending=(0, 1), state_dtype=torch.float32, pool=4), seed=31
    )
    args[19][slots[1].long()] = 4
    with pytest.raises(AssertionError, match="num_accepted_tokens"):
        with validating(op):
            op(*args)


def test_guard_refuses_a_shared_slot() -> None:
    """Two requests on one slot both replay, commit and cache into it in one launch: a race."""
    _, _, _, args = _build(
        dict(batch=2, num_spec=3, pending=(0, 1), state_dtype=torch.float32, pool=4), seed=32
    )
    args = list(args)
    args[18] = torch.tensor([2, 2], dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="each slot once"):
        with validating(op):
            op(*args)


def test_guard_refuses_a_shared_replay_slot() -> None:
    """Two requests on one replay slot, with distinct state slots, both replay from and cache into it."""
    _, _, _, args = _build(
        dict(batch=2, num_spec=3, pending=(0, 1), state_dtype=torch.float32, pool=6, replay_pool=4),
        seed=34,
    )
    args = list(args)
    args[-1] = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="each once"):
        with validating(op):
            op(*args)


def test_guard_refuses_a_misaligned_operand() -> None:
    """The kernels take every token, weight and pool operand as 16-byte aligned without checking: a gate
    starting one element into its buffer would be read from the wrong address."""
    _, _, _, args = _build(
        dict(batch=2, num_spec=3, pending=(0, 1), state_dtype=torch.float32, pool=4), seed=33
    )
    args = list(args)
    g = args[9]
    buffer = torch.empty(g.numel() + 1, dtype=g.dtype, device="cuda")
    shifted = buffer[1:].view(g.shape)
    shifted.copy_(g)
    args[9] = shifted
    with pytest.raises(AssertionError, match="16-byte aligned"):
        with validating(op):
            op(*args)


@pytest.mark.parametrize(
    "kernel, spec",
    [
        ("shared", dict(batch=1, num_spec=3, pending=(2,), state_dtype=torch.bfloat16, pool=8)),
        (
            "target",
            dict(
                batch=64,
                num_spec=3,
                pending=tuple(n % 4 for n in range(64)),
                state_dtype=torch.float32,
                pool=72,
            ),
        ),
        (
            "shared",
            dict(
                batch=3,
                num_spec=4,
                pending=(0, 2, 4),
                state_dtype=torch.float32,
                pool=8,
                replay_pool=6,
            ),
        ),
    ],
    ids=["mtp3-1-request-bf16-pool", "mtp3-64-requests", "mtp4-replay-pool"],
)
def test_planned_launch_matches_the_first_launch(kernel, spec) -> None:
    """A call whose argument signature was seen launches the recorded plan without the checks: its output and
    every in-place update equal those of the call that made the plan, bit for bit, and a call of another batch
    size does not reuse that plan. An fp32 state with at most three drafts runs the target's kernel; other calls
    the shared one."""
    from tensorrt_llm._torch.custom_ops import cute_dsl_kimi_k3_kda_mtp_ops as kda_mtp
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.kernels.ssm import (  # noqa: E501
        kda_mtp_verify as target_kernel,
    )

    def plans():
        if kernel == "shared":
            return kda_mtp._launch_plans
        return {sig: plan for sig, plan in target_kernel._plans.items() if plan is not None}

    seed = 41 + spec["batch"]
    first_records, _, _, first_args = _build(spec, seed)
    second_records, _, _, second_args = _build(spec, seed)
    kda_mtp._launch_plans.clear()
    target_kernel._plans.clear()
    first = op(*first_args)
    assert len(plans()) == 1, "the first call records its launch plan"
    second = op(*second_args)
    assert len(plans()) == 1, "the second call launches the recorded plan"
    assert torch.equal(first, second)
    for got, want in zip(second_records, first_records):
        assert torch.equal(got, want), "the planned launch updated the pools differently"
    other = dict(spec, batch=2, pending=spec["pending"][:1] * 2)
    _, _, _, other_args = _build(other, seed + 1)
    op(*other_args)
    assert len(plans()) == 2, "a call of another batch size plans its own launch"


def _shared_verify(args) -> torch.Tensor:
    """The shared tensor-core verify (``trtllm::kda_mtp_decode``) on the op's positional arguments."""
    (
        x_q,
        x_k,
        x_v,
        w_q,
        w_k,
        w_v,
        cs_q,
        cs_k,
        cs_v,
        g,
        beta,
        a_log,
        dt_bias,
        state,
        k_cache,
        g_cache,
        v_cache,
        beta_cache,
        slots,
        num_accepted,
        num_spec,
        lower_bound,
        scale,
        onorm_g,
        onorm_weight,
        onorm_eps,
        replay,
    ) = args
    return torch.ops.trtllm.kda_mtp_decode(
        x_q=x_q,
        x_k=x_k,
        x_v=x_v,
        w_q=w_q,
        w_k=w_k,
        w_v=w_v,
        cs_q=cs_q,
        cs_k=cs_k,
        cs_v=cs_v,
        g=g,
        beta=beta,
        A_log=a_log,
        dt_bias=dt_bias,
        recurrent_state=state,
        k_cache=k_cache,
        g_cache=g_cache,
        v_cache=v_cache,
        beta_cache=beta_cache,
        ssm_state_indices=slots,
        cu_seqlens=None,
        num_spec=num_spec,
        num_accepted_tokens=num_accepted,
        lower_bound=lower_bound,
        scale=scale,
        zero_accepted_hint=False,
        regular_metadata_hint=False,
        packed_token_layout=True,
        onorm_g=onorm_g,
        onorm_weight=onorm_weight,
        onorm_eps=onorm_eps,
        fuse_output_norm=True,
        replay_state_indices=replay,
    )


@pytest.mark.parametrize(
    "spec",
    [
        dict(batch=1, num_spec=3, pending=(3,), state_dtype=torch.float32, pool=4),
        dict(
            batch=16,
            num_spec=3,
            pending=tuple(n % 4 for n in range(16)),
            state_dtype=torch.float32,
            pool=20,
        ),
        dict(
            batch=5,
            num_spec=2,
            pending=(2, 0, 1, 2, 1),
            state_dtype=torch.float32,
            pool=9,
            replay_pool=7,
        ),
        dict(
            batch=28,
            num_spec=3,
            pending=tuple((3 * n) % 4 for n in range(28)),
            state_dtype=torch.float32,
            pool=30,
        ),
    ],
    ids=["mtp3-1", "mtp3-16", "mtp2-replay-pool", "mtp3-28"],
)
def test_matches_the_shared_kernel(spec) -> None:
    """Against the shared tensor-core verify on the same inputs: the replay caches and conv windows bit for bit
    (both kernels compute q, k, the gates, beta and v with the same instructions), a committed state at least as
    close to the fp32 reference, and outputs as close to it (the root mean square of their error within 2%)."""
    seed = 61 + spec["batch"]
    target_records, slots, _, target_args = _build(spec, seed)
    shared_records, _, _, shared_args = _build(spec, seed)
    want = op.reference(*target_args)
    target_out = op(*target_args)
    shared_out = _shared_verify(shared_args)
    state_index = 3
    for index, (got, other) in enumerate(zip(target_records, shared_records)):
        if index != state_index:
            assert torch.equal(got, other), f"record {index} differs from the shared kernel's"
    rows = slots.long()
    reference = want[1][rows].float()
    scale = reference.abs().max().item()
    target_err = (target_args[13][rows].float() - reference).abs().max().item() / scale
    shared_err = (shared_args[13][rows].float() - reference).abs().max().item() / scale
    assert target_err <= shared_err, (target_err, shared_err)
    ref_out = want[0].float()

    def rms_error(out):
        return (out.float() - ref_out).pow(2).mean().sqrt().item()

    assert rms_error(target_out) <= 1.02 * rms_error(shared_out), (
        rms_error(target_out),
        rms_error(shared_out),
    )


def test_a_request_does_not_depend_on_its_batch() -> None:
    """A request verified alone and as one of 24 gets the same output rows, state and caches bit for bit: each
    (head, request) tile runs the same instructions whatever the grid."""
    spec = dict(
        batch=24,
        num_spec=3,
        pending=tuple(n % 4 for n in range(24)),
        state_dtype=torch.float32,
        pool=30,
    )
    _, slots, replay, batch_args = _build(spec, seed=71)
    _, _, _, single_args = _build(spec, seed=71)
    out = op(*batch_args)
    n, steps = 5, 1 + spec["num_spec"]
    rows = slice(n * steps, (n + 1) * steps)
    args = list(single_args)
    for index in (0, 1, 2, 9, 10, 23):  # x_q, x_k, x_v, g, beta, onorm_g: the request's token rows
        args[index] = single_args[index][:, rows]
    args[18] = single_args[18][n : n + 1].clone()
    single_out = op(*args)
    assert torch.equal(single_out[0], out[0, rows])
    s, r = slots[n].long(), replay[n].long()
    assert torch.equal(single_args[13][s], batch_args[13][s])
    for index in (6, 7, 8, 14, 15, 16, 17):  # conv windows and replay caches
        assert torch.equal(single_args[index][r], batch_args[index][r])


# The gated entry's own cells, then the verify steps the target runs through it (layers/kda.py: generation-only
# verify steps of at most 32 rows): every request count of one to eight, MTP-1 to MTP-3.
GATED_CELLS: tuple[Cell, ...] = (
    gated_op.CELLS
    + tuple(
        Cell(
            why=f"MTP-3 verify of {b} requests, 0..3 drafts pending, fp32 pool",
            spec=dict(
                batch=b,
                num_spec=3,
                pending=tuple((n * 5 + b) % 4 for n in range(b)),
                state_dtype=torch.float32,
                pool=b + 4,
            ),
        )
        for b in (2, 3, 4, 5, 6, 7)
    )
    + (
        Cell(
            why="MTP-2 verify of 10 requests, replay caches in a pool of their own",
            spec=dict(
                batch=10,
                num_spec=2,
                pending=tuple(n % 3 for n in range(10)),
                state_dtype=torch.float32,
                pool=14,
                replay_pool=12,
            ),
        ),
        Cell(
            why="MTP-1 verify of 3 requests",
            spec=dict(batch=3, num_spec=1, pending=(1, 0, 1), state_dtype=torch.float32, pool=6),
        ),
    )
)

#: The fused input projection's row width at TP4 ([q | k | v | f_a | g_a | b | padding]): gate_in is a column
#: section of its rows, as layers/kda.py passes it.
PROJ_WIDTH = 3 * DIM + BFA_WIDTH


def _gated(args, seed: int):
    """``(gated, unfused)``: the gated entry's positional arguments for ``_build``'s call -- ``gate_in`` a column
    section of fused-projection rows, ``f_b`` / ``g_b`` random up projections -- and the same call's
    ``kda_mtp_decode`` arguments with the gates from the layer's batched GEMM (``layers/kda.py``)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    tokens = args[0].shape[1]
    rows = torch.randn(tokens, PROJ_WIDTH, generator=gen, device="cuda").to(torch.bfloat16)
    gate_in = rows[:, 3 * DIM : 3 * DIM + 2 * HEAD_DIM]
    fb_gb = (torch.randn(2 * DIM, HEAD_DIM, generator=gen, device="cuda") * HEAD_DIM**-0.5).to(
        torch.bfloat16
    )
    pair = gate_in.reshape(-1, 2, HEAD_DIM).transpose(0, 1)
    gates = torch.bmm(pair, fb_gb.view(2, DIM, HEAD_DIM).transpose(1, 2))
    unfused = list(args)
    unfused[9], unfused[23] = _heads(gates[0]), _heads(gates[1])
    gated = (*args[:9], gate_in, *args[10:23], fb_gb[:DIM], fb_gb[DIM:], *args[24:])
    return gated, tuple(unfused)


@pytest.mark.parametrize("cell", GATED_CELLS, ids=[c.why[:44] for c in GATED_CELLS])
def test_gated_certified_cells(cell, certifying) -> None:  # noqa: F811 -- pytest resolves the fixture by this name
    """The gated entry against its reference (the bands of ``test_certified_cells``), and on GB300 (where the layer
    takes it) bit for bit what the layer's unfused form returns and writes: the batched GEMM's gate logits, then
    ``kda_mtp_decode``."""
    certifying(gated_op)
    seed = zlib.crc32(cell.why.encode()) % 2**31
    records, slots, _, args = _build(cell.spec, seed)
    unfused_records, _, _, unfused_base = _build(cell.spec, seed)
    gated, _ = _gated(args, seed + 1)
    _, unfused = _gated(unfused_base, seed + 1)
    want = gated_op.reference(*gated)
    out = gated_op(*gated)
    unfused_out = op(*unfused)
    if get_sm_version() == 103:
        assert torch.equal(out, unfused_out), "the output differs from the unfused form's"
        for index, (got, other) in enumerate(zip(records, unfused_records)):
            assert torch.equal(got, other), f"record {index} differs from the unfused form's"
    assert_within_ulp(
        out.reshape(-1, HEAD_DIM), want[0].reshape(-1, HEAD_DIM), element_ulp=4, rms_ulp=1.5
    )
    rows = slots.long()
    got_state, want_state = args[13][rows].float(), want[1][rows].float()
    torch.testing.assert_close(
        got_state, want_state, rtol=0.0, atol=STATE_BAND * want_state.abs().max().item()
    )


def test_gated_replays_in_a_cuda_graph() -> None:
    """A captured gated call (the fused kernel is a programmatic dependent launch) replays to the eager call's
    output and pool updates bit for bit."""
    spec = dict(batch=4, num_spec=3, pending=(3, 0, 1, 2), state_dtype=torch.float32, pool=8)
    eager_records, _, _, eager_base = _build(spec, seed=81)
    graph_records, _, _, graph_base = _build(spec, seed=81)
    fresh = [r.clone() for r in graph_records]
    eager_args, _ = _gated(eager_base, 82)
    graph_args, _ = _gated(graph_base, 82)
    eager_out = gated_op(*eager_args)
    gated_op(*graph_args)  # compiles outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = gated_op(*graph_args)
    for record, saved in zip(graph_records, fresh):
        record.copy_(saved)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out, eager_out)
    for got, want in zip(graph_records, eager_records):
        assert torch.equal(got, want)


def test_gated_guard_refuses_misaligned_gate_rows() -> None:
    """The fused kernel copies gate_in in 16-byte chunks without checking: rows that start off a 16-byte boundary
    would be read from the wrong address."""
    _, _, _, args = _build(
        dict(batch=2, num_spec=3, pending=(0, 1), state_dtype=torch.float32, pool=4), seed=83
    )
    gated, _ = _gated(args, 84)
    gated = list(gated)
    tokens = gated[9].shape[0]
    buffer = torch.zeros(tokens, 2 * HEAD_DIM + 4, dtype=torch.bfloat16, device="cuda")
    gated[9] = buffer[:, 4:]
    with pytest.raises(AssertionError, match="16-byte aligned"):
        with validating(gated_op):
            gated_op(*gated)

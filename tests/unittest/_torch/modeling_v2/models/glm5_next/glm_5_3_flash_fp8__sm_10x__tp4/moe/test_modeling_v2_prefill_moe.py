# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the glm5_next fp8 tp4 prefill_moe entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.moe.grouped_blockwise_gemm import (  # noqa: E501
    grouped_blockwise_fp8_gemm,
    grouped_blockwise_fp8_gemm_gathered,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.moe.prefill_moe import (  # noqa: E501
    ROUTE_WORDS,
    PrefillMoeWorkspace,
    _expert_layout,
    prefill_moe_routed,
    route,
    route_reference,
    route_rows,
    unpack_routes,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.moe.prefill_moe import (  # noqa: E501
    prefill_moe as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="the glm5_next fp8 tp4 entries are certified on sm_100 and sm_103",
)

#: GLM-5.3-Flash at moe_tp4.
_GLM = dict(e=288, h=4096, i=512)

#: The routing weights: the kernel's sigmoid (``0.5 * tanh(0.5 * x) + 0.5`` with libdevice's
#: tanhf) and divisions are within a few FP32 ulp of torch's, and a weight is a ratio of their
#: sums: well under 1e-5 relative. A wrong expert, normalization or scaling factor is off by O(1).
_WEIGHT_RTOL = 1e-5


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Both sides take the same FP8 inputs and weights, round the FC1 output to BF16 and
    requantize the intermediate 1 x 128 to FP8. They differ in the order of the FP32 sums of
    the GEMMs (about 1e-7 relative), so a BF16 FC1 output rounds the other way at a rate of
    about 1e-4 and then moves an FP8 code of the intermediate one step (12.5% of it) about
    once in 30: a relative L2 error of a few 1e-4 on the routed output. A wrong expert, slot
    weight, clamp or scale is off by an expert's whole contribution, O(10%) of a row."""
    err = (out.float() - ref.float()).norm() / ref.float().norm()
    assert err < 1e-3, f"relative L2 error {err:.2e}"
    assert torch.isfinite(out).all()


def _build(spec: dict, seed: int) -> list:
    """One rank's experts at moe_tp4 shapes and FP8 rows with 1 x 128 scales, O(1) outputs.

    The routing choices ``sigmoid(logit) + bias`` are a per-row permutation of a grid 1.4e-3
    apart, so the top-8 and their order are the same however the sigmoid rounds: the
    reference's sort and the kernel's selection pick the same experts in the same slots.
    The addend is the shared expert's output in the model.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    t, e, h, i = spec["t"], spec["e"], spec["h"], spec["i"]

    def fp8(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=g, device="cuda") * 0.25).to(torch.float8_e4m3fn)

    def scales(*shape: int, fan_in: int) -> torch.Tensor:
        return torch.rand(*shape, generator=g, device="cuda") * fan_in**-0.5 + 0.5 * fan_in**-0.5

    x = torch.randn(t, h, generator=g, device="cuda").to(torch.bfloat16)
    x_fp8, x_scale = torch.ops.trtllm.fp8_quantize_1x128(x)
    bias = (torch.rand(e, generator=g, device="cuda") - 0.5) * 0.2
    grid = torch.linspace(0.3, 0.7, e, device="cuda")
    order = torch.rand(t, e, generator=g, device="cuda").argsort(dim=1)
    logits = torch.logit(grid[order] - bias).contiguous()
    w31, s31 = fp8(e, 2 * i, h), scales(e, 2 * i // 128, h // 128, fan_in=h)
    w2, s2 = fp8(e, h, i), scales(e, h // 128, i // 128, fan_in=i)
    addend = (torch.randn(t, h, generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    return [
        x_fp8,
        x_scale,
        logits,
        bias,
        2.5,
        10.0,
        w31,
        s31,
        w2,
        s2,
        addend,
        PrefillMoeWorkspace(),
    ]


def _check_routing(args: list) -> None:
    """The selected experts in slot order exactly, and their weights within ``_WEIGHT_RTOL``."""
    logits, bias, scaling = args[2], args[3], args[4]
    ids, wts = route(logits, bias, scaling)
    ref_ids, ref_wts = route_reference(logits, bias, scaling)
    assert torch.equal(ids, ref_ids), "a row routes to other experts or slots"
    torch.testing.assert_close(wts, ref_wts, rtol=_WEIGHT_RTOL, atol=0.0, equal_nan=True)


def _check(args: list) -> None:
    """The routing, then the routed experts alone (the addend zeroed: the shared expert's
    output is about 13 times the routed one and would hide a lost pair), then the sum with the
    addend."""
    _check_routing(args)
    routed = list(args)
    routed[10] = torch.zeros_like(args[10])
    _compare(op(*routed), op.reference(*routed))
    _compare(op(*args), op.reference(*args))


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    _check(_build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31))


def test_clamp_is_applied() -> None:
    """A tiny SwiGLU limit makes the clamped and unclamped products disagree; the op must match
    the clamped reference."""
    args = _build(dict(t=2048, **_GLM), seed=7)
    args[5] = 0.05
    _check(args)


def test_expert_layout_with_empty_segments_and_partial_histogram():
    """Two count blocks, a partial last tile, empty experts and a power-of-two expert count."""
    counts = [0, 1, 127, 128, 129, 0, 0, 256, 0, 512, 0, 0, 1000, 0, 0, 7]
    ids = torch.tensor(
        [i for i, n in enumerate(counts) for _ in range(n)], dtype=torch.int32, device="cuda"
    )
    starts, tiles, rows = [], [], []
    for expert, n in enumerate(counts):
        starts.append(128 * len(tiles))
        tiles.extend([expert] * ((n + 127) // 128))
        rows.extend(min(128, n - 128 * k) for k in range((n + 127) // 128))
    tiles.extend([-1, -1])
    cursor, tile_expert, tile_rows = _expert_layout(ids, len(counts), len(tiles) * 128)
    assert cursor.tolist() == starts
    assert tile_expert.tolist() == tiles
    assert tile_rows[: len(rows)].tolist() == rows
    # With the caller's counts buffer: the same layout, and the counts come back zero.
    buf = torch.zeros(len(counts), dtype=torch.int32, device="cuda")
    again = _expert_layout(ids, len(counts), len(tiles) * 128, counts=buf)
    assert torch.equal(again[0], cursor)
    assert torch.equal(again[1], tile_expert)
    # The rows of the two padding tiles past the routed ones are never written.
    assert torch.equal(again[2][: len(rows)], tile_rows[: len(rows)])
    assert not bool(buf.any())


def test_skewed_routing() -> None:
    """Most rows on a few experts: segments of many tiles next to empty experts."""
    args = _build(dict(t=2048, **_GLM), seed=11)
    args[2][:, :4] += 100.0
    _check(args)


def test_workspace_serves_a_smaller_step() -> None:
    """A step after a larger one runs on dense views of the larger buffers."""
    workspace = PrefillMoeWorkspace()
    for t, seed in ((2048, 21), (37, 22)):
        args = _build(dict(t=t, **_GLM), seed=seed)
        args[11] = workspace
        with validating(op):
            out = op(*args)
        _compare(out, op.reference(*args))


def test_one_row_scale_from_the_gather() -> None:
    """A one-token prefill: the target all-gathers the scales row-major (a fresh ``[1, K / 128]``
    tensor) and transposes them back, which leaves the size-1 column's stride at K / 128."""
    args = _build(dict(t=1, **_GLM), seed=31)
    gathered = args[1].t().clone(memory_format=torch.contiguous_format)
    args[1] = gathered.t().contiguous()
    assert args[1].shape[1] == 1 and args[1].stride(1) != 1
    with validating(op):
        out = op(*args)
    _compare(out, op.reference(*args))


def test_nan_logits_route_in_range() -> None:
    """A row of NaN router logits must not index past the experts (a device-side assert on every
    rank): it routes to experts 0 to 7 with NaN weights, so its output is NaN. A row with some
    NaN logits routes among its numbers. Every other row is unaffected."""
    args = _build(dict(t=37, **_GLM), seed=23)
    logits = args[2]
    logits[5] = float("nan")
    logits[6, ::2] = float("nan")
    ids, wts = route(logits, args[3], args[4])
    assert torch.equal(ids[5], torch.arange(8, dtype=torch.int32, device="cuda"))
    assert bool(torch.isnan(wts[5]).all())
    assert bool((ids[6] % 2 == 1).all()) and bool(torch.isfinite(wts[6]).all())
    _check_routing(args)
    out, ref = op(*args), op.reference(*args)
    torch.cuda.synchronize()
    assert bool(torch.isnan(out[5]).all()) and bool(torch.isnan(ref[5]).all())
    keep = torch.ones(out.shape[0], dtype=torch.bool, device="cuda")
    keep[5] = False
    _compare(out[keep], ref[keep])
    # The NaN row left nothing behind that breaks the next call.
    clean = _build(dict(t=37, **_GLM), seed=24)
    _compare(op(*clean), op.reference(*clean))


def test_guard_refuses_mismatched_expert_counts() -> None:
    """Expert ids come from the logits' width: a bias, weight or scale of fewer experts is
    indexed past its end."""
    args = _build(dict(t=37, **_GLM), seed=25)
    for index in (3, 6, 7, 8, 9):
        bad = list(args)
        bad[index] = args[index][:-1]
        with pytest.raises(AssertionError):
            with validating(op):
                op(*bad)


def _bucket(spec: dict, seed: int) -> tuple[list, list, int]:
    """A graph bucket of ``t`` rows whose rows from ``live`` on are identical padding rows (as the
    engine's zero token ids make them): ``prefill_moe``'s arguments and ``prefill_moe_routed``'s,
    whose routes give the padding rows no experts, and the live count."""
    t, live = spec["t"], spec["live"]
    args = _build(dict(t=t, e=spec["e"], h=spec["h"], i=spec["i"]), seed)
    if live < t:
        for index in (0, 2, 10):
            args[index][live + 1 :] = args[index][live : live + 1]
        args[1][:, live + 1 :] = args[1][:, live : live + 1]
    count = torch.tensor([live], dtype=torch.int32, device="cuda")
    routes = route_rows(args[2], args[3], args[4], count, 0)
    routed = [args[0], args[1], routes, *args[5:]]
    return args, routed, live


@pytest.mark.parametrize(
    "cell", prefill_moe_routed.CELLS, ids=[c.why[:44] for c in prefill_moe_routed.CELLS]
)
def test_routed_certified_cells(cell, certifying):  # noqa: F811
    """The routed entry against its reference, and against routing every row: the live rows'
    routes are ``route``'s bit for bit, the padding rows route nowhere and return the addend, and
    every live row's output is bit for bit the one of the step that routes its padding rows too."""
    certifying(prefill_moe_routed)
    seed = zlib.crc32(cell.why.encode()) % 2**31
    full_args, args, live = _bucket(cell.spec, seed)
    ids, wts = unpack_routes(args[2])
    ref_ids, ref_wts = route(full_args[2], full_args[3], full_args[4])
    assert torch.equal(ids[:live], ref_ids[:live])
    assert torch.equal(wts[:live].view(torch.int32), ref_wts[:live].view(torch.int32))
    assert bool((ids[live:] == cell.spec["e"]).all()) and bool((wts[live:] == 0).all())
    out = prefill_moe_routed(*args)
    _compare(out, prefill_moe_routed.reference(*args))
    every = op(*full_args)
    assert torch.equal(out[:live].view(torch.int16), every[:live].view(torch.int16))
    assert torch.equal(out[live:].view(torch.int16), args[8][live:].view(torch.int16))


def test_route_rows_offsets_and_packing() -> None:
    """``route_rows`` on a rank's block: row ``i`` is step row ``first_row + i``, so the live count
    cuts the block where it says; the packed words are ``route``'s ids and weights bit for bit."""
    args = _build(dict(t=768, **_GLM), seed=41)
    logits, bias, scaling = args[2], args[3], args[4]
    ids, wts = route(logits, bias, scaling)
    for first_row, live in ((1536, 2000), (0, 768), (2304, 2304), (768, 5000)):
        count = torch.tensor([live], dtype=torch.int32, device="cuda")
        routes = route_rows(logits, bias, scaling, count, first_row)
        assert routes.shape == (768, ROUTE_WORDS) and routes.dtype == torch.float32
        got_ids, got_wts = unpack_routes(routes)
        cut = min(max(live - first_row, 0), 768)
        assert torch.equal(got_ids[:cut], ids[:cut])
        assert torch.equal(got_wts[:cut].view(torch.int32), wts[:cut].view(torch.int32))
        assert bool((got_ids[cut:] == _GLM["e"]).all()) and bool((got_wts[cut:] == 0).all())
    plain = route_rows(logits, bias, scaling)
    got_ids, got_wts = unpack_routes(plain)
    assert torch.equal(got_ids, ids) and torch.equal(
        got_wts.view(torch.int32), wts.view(torch.int32)
    )


def test_routed_guard_refuses_bad_routes() -> None:
    """Routes of the wrong width, dtype or an expert id past the experts index past the tables."""
    _, args, _ = _bucket(dict(t=37, live=30, **_GLM), seed=43)
    bad = list(args)
    bad[2] = args[2][:, :8].contiguous()
    with pytest.raises(AssertionError):
        with validating(prefill_moe_routed):
            prefill_moe_routed(*bad)
    bad[2] = args[2].clone()
    bad[2].view(torch.int32)[3, 2] = _GLM["e"] + 1
    with pytest.raises(AssertionError):
        with validating(prefill_moe_routed):
            prefill_moe_routed(*bad)


@pytest.mark.parametrize(
    "fc1_tactic, fc2_tactic",
    [
        (None, None),
        ((False, (128, 128), (1, 4), False), (False, (128, 128), (1, 4), False)),
    ],
    ids=["default-tactics", "four-cta-clusters"],
)
def test_grouped_gemms_store_only_routed_rows(fc1_tactic, fc2_tactic) -> None:
    """With ``tile_rows`` the GEMMs store each used tile in 32-row slabs and skip the slabs past
    the rows that hold routed pairs: the routed rows bit for bit the subtile epilogue's values,
    the skipped slabs as they were (a segment's partial last tile, an expert of many tiles)."""
    args = _build(dict(t=1500, **_GLM), seed=51)
    x, x_scale, logits, bias, scaling, _, w31, s31, w2, s2 = args[:10]
    logits[:200, :4] += 100.0  # a few experts with several tiles
    ids = route_rows(logits, bias, scaling).view(torch.int32)
    rows = x.shape[0]
    pairs = rows * 8
    cap = -(-(pairs + 288 * 127) // 128) * 128
    _, tile_expert, tile_rows = _expert_layout(ids, 288, cap, pairs, ROUTE_WORDS)
    flat = ids[:, :8].reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=288)
    starts = torch.cumsum((counts + 127) // 128, 0) * 128 - ((counts + 127) // 128) * 128
    rank = torch.arange(pairs, device="cuda") - torch.repeat_interleave(
        torch.cumsum(counts, 0) - counts, counts
    )
    dest = torch.empty(pairs, dtype=torch.long, device="cuda")
    dest[order] = starts.repeat_interleave(counts) + rank
    row_index = torch.full((cap,), -1, dtype=torch.int32, device="cuda")
    row_index[dest] = (torch.arange(pairs, device="cuda") // 8).int()
    stored = torch.zeros(cap, dtype=torch.bool, device="cuda")
    stored[dest] = True
    used = (tile_expert >= 0).repeat_interleave(128)
    assert bool(stored[~used].logical_not().all())
    # A slab of 32 rows is written when it holds a routed row.
    slabs = torch.arange(cap, device="cuda") % 128 // 32
    written = used & (
        slabs < (tile_rows.clamp(min=0) + 31).div(32, rounding_mode="floor").repeat_interleave(128)
    )
    assert bool(written[stored].all()) and bool((~written).any())
    sentinel = -12345.0

    def check(full: torch.Tensor, part: torch.Tensor) -> None:
        assert torch.equal(full[stored].view(torch.int16), part[stored].view(torch.int16))
        assert bool((part[~written] == sentinel).all()), "a slab without a routed row was written"

    h1_full = torch.zeros(cap, 1024, dtype=torch.bfloat16, device="cuda")
    h1_part = torch.full_like(h1_full, sentinel)
    grouped_blockwise_fp8_gemm_gathered(
        x, x_scale, row_index, w31, s31, tile_expert, h1_full, fc1_tactic
    )
    grouped_blockwise_fp8_gemm_gathered(
        x, x_scale, row_index, w31, s31, tile_expert, h1_part, fc1_tactic, tile_rows
    )
    check(h1_full, h1_part)
    g = torch.Generator(device="cuda").manual_seed(52)
    act = (torch.randn(cap, 512, generator=g, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    act_scale = torch.rand(4, cap, generator=g, device="cuda") * 0.01 + 0.001
    y_full = torch.zeros(cap, 4096, dtype=torch.bfloat16, device="cuda")
    y_part = torch.full_like(y_full, sentinel)
    grouped_blockwise_fp8_gemm(act, act_scale, w2, s2, tile_expert, y_full, fc2_tactic)
    grouped_blockwise_fp8_gemm(act, act_scale, w2, s2, tile_expert, y_part, fc2_tactic, tile_rows)
    check(y_full, y_part)

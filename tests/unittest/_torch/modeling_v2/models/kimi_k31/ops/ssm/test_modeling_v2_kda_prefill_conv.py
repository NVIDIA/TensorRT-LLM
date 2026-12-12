# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 kda_prefill_conv entry.

Each cell packs ragged sequences into the [T, 4D] fused [q | k | v | g] projection the KDA layer hands the
convolution, against a padded-slot convolution pool; outputs within the engine convolution test's band of an fp32
causal convolution, the updated windows bit for bit, every other slot untouched.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm import kda_prefill_conv as conv_ops
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_prefill_conv import (
    kda_packed_prefill_conv,
    kda_prefill_conv,
    kda_retained_prefill_conv,
)

from ._kda_ops_util import HEAD_DIM, bits, clone_strided, generator, padded_slots, requires_sm103

__extra_import_path__ = ["../../../..", "../.."]
from _k31_utils import on_sm, sample_cells  # noqa: E402
from _validating import certifying  # noqa: E402,F401 — path above; fixture by name

pytestmark = requires_sm103

#: A boundary and a typical cell of ``kda_prefill_conv.CELLS``.
_CELLS = sample_cells(kda_prefill_conv.CELLS, size_key="pool_slots")[:2]


# One bf16 rounding (2**-9) on top of the kernel's fast SiLU, h + h * tanh.approx(h) with h = x / 2, whose relative
# error the kernel bounds by 1.3% wherever it keeps the fast form (h >= -2; groups below are recomputed exactly).
RTOL, ATOL = 1.5e-2, 1e-4


def _inputs(spec, gen):
    heads, lengths = spec["heads"], spec["seq_lens"]
    dim = heads * HEAD_DIM
    total = sum(lengths)
    # Pre-activations of standard deviation ~1.4: both the fast SiLU and its exact recompute (x < -4) run.
    src = torch.randn(total, 4 * dim, generator=gen, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(3 * dim, 4, generator=gen, device="cuda") * 0.7).to(torch.bfloat16)
    pool = padded_slots(spec["pool_slots"], (3 * dim, 3), torch.bfloat16)
    pool.copy_(torch.randn(pool.shape, generator=gen, device="cuda") * 0.5)
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    starts = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    n = len(lengths)
    slots = torch.arange(spec["pool_slots"] - 1, spec["pool_slots"] - 1 - n, -1, dtype=torch.int32)
    has_init = torch.tensor(spec["has_init"], dtype=torch.bool, device="cuda")
    return src, weight, pool, starts, slots.cuda(), has_init, max(lengths)


@pytest.mark.parametrize("cell", _CELLS, ids=[c.why[:60] for c in _CELLS])
@torch.inference_mode()
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    certifying(kda_prefill_conv)
    src, weight, pool, starts, slots, has_init, max_seqlen = _inputs(cell.spec, generator(cell))
    ref_pool = clone_strided(pool)
    outputs = kda_prefill_conv(src, weight, pool, starts, slots, has_init, max_seqlen)
    expected = kda_prefill_conv.reference(
        src, weight, ref_pool, starts, slots, has_init, max_seqlen
    )
    for got, ref in zip(outputs, expected):
        torch.testing.assert_close(got, ref, rtol=RTOL, atol=ATOL)
    assert torch.equal(bits(pool), bits(ref_pool)), "convolution pool differs"


@on_sm(103)
@pytest.mark.parametrize(
    "cell",
    kda_retained_prefill_conv.CELLS,
    ids=[f"{c.spec['seq_lens']}-{c.spec['has_init']}" for c in kda_retained_prefill_conv.CELLS],
)
@torch.inference_mode()
def test_retained_prefill_conv_cells_and_reference(monkeypatch, cell, certifying):  # noqa: F811
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm import (
        rubin_kda_prefill_ops as kda_ops,
    )

    certifying(kda_retained_prefill_conv)
    src, weight, pool, starts, slots, has_init, max_seqlen = _inputs(cell.spec, generator(cell))
    stock_pool = clone_strided(pool)
    ref_pool = clone_strided(pool)

    retained_flags: list[bool] = []
    orig_conv = kda_ops.kda_prefill_conv

    def _spy_conv(*args, **kwargs):
        retained_flags.append(bool(kwargs.get("retain_accumulators", False)))
        return orig_conv(*args, **kwargs)

    monkeypatch.setattr(kda_ops, "kda_prefill_conv", _spy_conv)
    actual = kda_retained_prefill_conv(src, weight, pool, starts, slots, has_init, max_seqlen)
    assert retained_flags == [True], "retained conv silently fell back to stock"

    monkeypatch.setattr(kda_ops, "kda_prefill_conv", orig_conv)
    expected_stock = kda_prefill_conv(src, weight, stock_pool, starts, slots, has_init, max_seqlen)
    expected_ref = kda_retained_prefill_conv.reference(
        src, weight, ref_pool, starts, slots, has_init, max_seqlen
    )
    for got, stock, ref in zip(actual, expected_stock, expected_ref, strict=True):
        assert torch.equal(bits(got), bits(stock))
        torch.testing.assert_close(got, ref, rtol=RTOL, atol=ATOL)
    assert torch.equal(bits(pool), bits(stock_pool))
    assert torch.equal(bits(pool), bits(ref_pool))


@on_sm(103)
def test_retained_prefill_conv_preserves_silu_group_and_window(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm import (
        rubin_kda_prefill_ops as kda_ops,
    )

    channels = 3 * 96 * HEAD_DIM
    src = torch.empty((8192, 4 * 96 * HEAD_DIM), device="cuda", dtype=torch.bfloat16)
    # One deep-negative lane changes the SiLU formula for the entire 8-token, 256-channel group.
    values = torch.linspace(-3.9, 1.0, 256, device="cuda", dtype=src.dtype)
    src[:, :channels].copy_(values.repeat(channels // 256))
    src[::16, :channels:256] = -10
    taps = torch.tensor([0.125, -0.25, 0.125, 1.0], device="cuda", dtype=src.dtype)
    weight = taps.expand(channels, 4).contiguous()
    starts = torch.tensor([0, 7, 8192], device="cuda", dtype=torch.int32)
    slots = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    has_init = torch.tensor([False, True], device="cuda")
    pool = padded_slots(3, (channels, 3), src.dtype)
    pool.normal_(generator=torch.Generator(device=src.device).manual_seed(591))
    reference_pool = clone_strided(pool)
    expected = kda_prefill_conv(src, weight, reference_pool, starts, slots, has_init, 8185)

    retained_flags: list[bool] = []
    orig_conv = kda_ops.kda_prefill_conv

    def _spy_conv(*args, **kwargs):
        retained_flags.append(bool(kwargs.get("retain_accumulators", False)))
        return orig_conv(*args, **kwargs)

    monkeypatch.setattr(kda_ops, "kda_prefill_conv", _spy_conv)
    actual = kda_retained_prefill_conv(src, weight, pool, starts, slots, has_init, 8185)
    assert retained_flags == [True]
    for got, ref in zip(actual, expected, strict=True):
        assert torch.equal(bits(got), bits(ref))
    assert torch.equal(bits(pool), bits(reference_pool))


@pytest.mark.cpu_only
def test_kda_prefill_conv_reference_handles_empty_sequence() -> None:
    """Reference handles equal adjacent starts (empty sequence) without raising in unfold."""
    channels = 3 * 384
    src = torch.randn((4, 4 * 384), dtype=torch.bfloat16)
    weight = torch.randn((channels, 4), dtype=torch.bfloat16)
    pool = torch.randn((2, channels, 3), dtype=torch.bfloat16)
    orig_slot0 = pool[0].clone()
    starts = torch.tensor([0, 0, 4], dtype=torch.int32)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    has_init = torch.tensor([True, False], dtype=torch.bool)
    q, k, v = kda_retained_prefill_conv.reference(src, weight, pool, starts, slots, has_init, 4)
    assert q.shape == (1, 4, 3, 128) and k.shape == q.shape and v.shape == q.shape
    assert torch.equal(pool[0], orig_slot0)

    # Fresh empty sequence zeros its slot.
    pool2 = torch.ones((1, channels, 3), dtype=torch.bfloat16)
    kda_retained_prefill_conv.reference(
        src[:0],
        weight,
        pool2,
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([False], dtype=torch.bool),
        0,
    )
    assert bool((pool2[0] == 0).all())


@on_sm(103)
@pytest.mark.parametrize(("capacity", "rows"), [(12288, 12288), (8192, 8160)])
def test_packed_ragged_grid_replays_changed_boundaries(monkeypatch, capacity, rows):
    heads, slots = 96, 6
    dim = heads * HEAD_DIM
    gen = torch.Generator(device="cuda").manual_seed(7223)
    full = torch.randn(capacity, 4 * dim, dtype=torch.bfloat16, device="cuda", generator=gen)
    src = full[:rows]
    weight = torch.randn(3 * dim, 4, dtype=src.dtype, device=src.device, generator=gen)
    initial = padded_slots(slots, (3 * dim, 3), src.dtype)
    initial.normal_(generator=gen)
    pool, reference_pool = clone_strided(initial), clone_strided(initial)
    starts = torch.tensor([0, 1, 3, 6, rows], dtype=torch.int32, device=src.device)
    indices = torch.tensor([3, 0, 5, 2], dtype=torch.int32, device=src.device)
    has_init = torch.tensor([True, False, True, False], device=src.device)

    def unexpected_fallback(*args):
        pytest.fail("aligned local prefill must use its specialized convolution")

    monkeypatch.setattr(conv_ops, "kda_prefill_conv", unexpected_fallback)
    # Exercise both run lengths. The captured grid must cover the device-side boundaries
    # even when the longest request exceeds the original host hint.
    for bound in (rows // 4, rows - 6):
        args = (src, weight, pool, starts, indices, has_init, bound)
        starts[-1] = capacity
        kda_packed_prefill_conv(full, *args[1:])
        starts[-1] = rows
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = kda_packed_prefill_conv(*args)

        for boundaries, new_slots in (
            ([0, 1, 3, 6, rows], [3, 0, 5, 2]),
            ([0, 0, 65, 129, rows], [3, -1, -2, 2]),
        ):
            starts.copy_(torch.tensor(boundaries, dtype=starts.dtype, device=src.device))
            indices.copy_(torch.tensor(new_slots, dtype=indices.dtype, device=src.device))
            has_init.logical_not_()
            pool.copy_(initial)
            reference_pool.copy_(initial)
            expected = kda_prefill_conv(
                src, weight, reference_pool, starts, indices, has_init, rows
            )
            graph.replay()
            for out, ref in zip(outputs, expected, strict=True):
                assert torch.equal(bits(out), bits(ref))
            assert torch.equal(bits(pool), bits(reference_pool))

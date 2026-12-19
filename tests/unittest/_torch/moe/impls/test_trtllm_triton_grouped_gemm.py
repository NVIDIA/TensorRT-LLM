# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct kernel contracts for trtllm_triton_grouped_gemm."""

from __future__ import annotations

import types

import pytest
import torch
from _torch.helpers import calc_diff
from _torch.moe.impls._triton_fp8_test_utils import (
    ACTIVATIONS,
    CORRECTNESS_SHAPES,
    EP_SHAPES,
    EP_SIZE,
    SHAPES_BY_NAME,
    MoeShape,
    _make_inputs,
    _run_moe_bf16_reference,
    requires_cuda,
    skip_unsupported,
)

import tensorrt_llm._torch.moe.fused_moe.cutlass.fp8_block_scales_triton as triton_impl
from tensorrt_llm._torch.moe.fused_moe import fused_moe_triton_fp8_block_scale
from tensorrt_llm._torch.moe.fused_moe.fused_moe_triton_fp8_block_scale import (
    _BLOCK_SIZE_M,
    _BLOCK_SIZE_M_LARGE,
    _block_size_m,
    moe_align_block_size,
    run_triton_fp8_block_scale_moe,
)
from tensorrt_llm._torch.moe.fused_moe.interface import ActivationType


def _local_slot_inputs(
    inputs: dict[str, torch.Tensor | int | float | None], ep_size: int, ep_rank: int
) -> dict[str, torch.Tensor | int | float | None]:
    """What one EP rank's ``TrtllmTritonFp8BlockScalesImpl.run_moe`` passes: the
    weights of its experts only, and every pair of another rank's expert
    clamped onto an edge slot with a zero scale (``_local_slot_ids``)."""
    num_local_experts = inputs["w3_w1"].shape[0] // ep_size
    slot_start = ep_rank * num_local_experts
    offsets = inputs["token_selected_experts"] - slot_start
    local_ids = offsets.clamp(0, num_local_experts - 1)
    local = slice(slot_start, slot_start + num_local_experts)
    return {
        **inputs,
        "token_selected_experts": local_ids,
        "token_final_scales": inputs["token_final_scales"] * (local_ids == offsets),
        "w3_w1": inputs["w3_w1"][local],
        "w3_w1_scales": inputs["w3_w1_scales"][local],
        "w2": inputs["w2"][local],
        "w2_scales": inputs["w2_scales"][local],
    }


def _assert_matches_reference(out: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    """Cosine difference and norms of the whole output and of every token, so
    that one wrong, missing or wrongly scaled row cannot hide in the aggregate.
    The cosine difference barely sees scale: 10% too large is 4.5e-3."""
    diff = calc_diff(out, ref).item()
    assert diff < 1e-2, f"shape={name} cosine-diff={diff:.4e} exceeds 1e-2"
    norm_ratio = (out.double().norm() / ref.double().norm()).item()
    assert abs(norm_ratio - 1) < 1e-2, (
        f"shape={name} norm ratio {norm_ratio:.4f} is off by 1% or more"
    )

    x, y = out.double(), ref.double()
    denominator = (x * x + y * y).sum(dim=-1)
    # A row both sides leave at zero (no pair of this rank's experts) matches.
    row_diff = torch.where(
        denominator > 0, 1 - 2 * (x * y).sum(dim=-1) / denominator.clamp_min(1e-300), 0.0
    )
    worst = row_diff.argmax().item()
    worst_diff = row_diff[worst].item()
    assert worst_diff < 1e-2, (
        f"shape={name} token {worst} cosine-diff={worst_diff:.4e} exceeds 1e-2"
    )

    # Rows the reference leaves near zero are held to a bound relative to the
    # largest row instead.
    out_norms, ref_norms = x.norm(dim=-1), y.norm(dim=-1)
    excess = (out_norms - ref_norms).abs() - (5e-2 * ref_norms + 1e-2 * ref_norms.max())
    worst = excess.argmax().item()
    assert excess[worst] <= 0, (
        f"shape={name} token {worst} norm {out_norms[worst]:.4e}, reference {ref_norms[worst]:.4e}"
    )


@skip_unsupported
@pytest.mark.parametrize("shape", CORRECTNESS_SHAPES, ids=lambda s: s.name)
@pytest.mark.parametrize("activation_type", ACTIVATIONS)
def test_fp8_matches_bf16_reference(shape: MoeShape, activation_type: int) -> None:
    inputs = _make_inputs(shape, activation_type=activation_type)

    out_fp8 = run_triton_fp8_block_scale_moe(**inputs)
    out_ref = _run_moe_bf16_reference(**inputs)

    assert out_fp8.shape == out_ref.shape == (shape.num_tokens, shape.hidden)
    assert out_fp8.dtype == torch.bfloat16

    _assert_matches_reference(out_fp8, out_ref, shape.name)


@skip_unsupported
@pytest.mark.parametrize("shape", CORRECTNESS_SHAPES, ids=lambda s: s.name)
def test_swiglu_clamp_matches_bf16_reference(shape: MoeShape) -> None:
    """A SwiGLU clamp reaches the gated-activation kernel and bites.

    The limit is chosen below the FC1 output range of ``_make_inputs``, so the
    unclamped output differs -- a dropped clamp would not just be inaccurate,
    it would be invisible without that check.
    """
    inputs = _make_inputs(shape, swiglu_limit=0.1)

    out_fp8 = run_triton_fp8_block_scale_moe(**inputs)
    out_ref = _run_moe_bf16_reference(**inputs)
    out_unclamped = run_triton_fp8_block_scale_moe(**{**inputs, "swiglu_limit": None})

    _assert_matches_reference(out_fp8, out_ref, shape.name)
    assert not torch.allclose(out_fp8, out_unclamped), "the clamp changed nothing"


@skip_unsupported
def test_clamp_is_rejected_for_a_non_swiglu_activation() -> None:
    """Geglu carries no clamp, so the kernel refuses one instead of applying
    the SwiGLU order to a GELU gate."""
    inputs = _make_inputs(
        CORRECTNESS_SHAPES[0], activation_type=int(ActivationType.Geglu), swiglu_limit=0.1
    )

    with pytest.raises(ValueError, match="clamps SwiGLU only"):
        run_triton_fp8_block_scale_moe(**inputs)


@pytest.mark.cpu_only
def test_block_size_m_threshold() -> None:
    """Pins the switch to the large tile, and which test shapes take it, so that
    moving the threshold cannot silently drop the 64-row path from the tests."""
    assert _block_size_m(257, 2, 8) == _BLOCK_SIZE_M_LARGE
    assert _block_size_m(256, 2, 8) == _BLOCK_SIZE_M

    def block_size_m(name: str) -> int:
        s = SHAPES_BY_NAME[name]
        num_local_experts = s.num_experts // (EP_SIZE if s in EP_SHAPES else 1)
        return _block_size_m(s.num_tokens, s.top_k, num_local_experts)

    for name in ("tiny_prefill", "tiny_prefill_topk1", "ep2_prefill"):
        assert block_size_m(name) == _BLOCK_SIZE_M_LARGE, name
    for name in ("tiny", "tiny_topk1", "ep2_decode"):
        assert block_size_m(name) == _BLOCK_SIZE_M, name


@skip_unsupported
@pytest.mark.parametrize(
    ("name", "block_size_m"),
    [
        ("tiny", _BLOCK_SIZE_M),
        ("tiny_prefill", _BLOCK_SIZE_M_LARGE),
        ("tiny_prefill_topk1", _BLOCK_SIZE_M_LARGE),
    ],
)
def test_one_block_size_reaches_the_alignment_and_both_gemms(
    name: str, block_size_m: int, monkeypatch
) -> None:
    """The kernel reads one expert id per BLOCK_SIZE_M rows of the alignment, so
    the alignment and both GEMMs must get the same block size."""
    seen = []
    align = fused_moe_triton_fp8_block_scale.moe_align_block_size
    gemm = fused_moe_triton_fp8_block_scale._invoke_bf16act_fp8w_moe_kernel

    def recording_align(topk_ids, block_size, num_experts):
        seen.append(block_size)
        return align(topk_ids, block_size, num_experts)

    def recording_gemm(*args, block_size_m, **kwargs):
        seen.append(block_size_m)
        return gemm(*args, block_size_m=block_size_m, **kwargs)

    monkeypatch.setattr(fused_moe_triton_fp8_block_scale, "moe_align_block_size", recording_align)
    monkeypatch.setattr(
        fused_moe_triton_fp8_block_scale, "_invoke_bf16act_fp8w_moe_kernel", recording_gemm
    )
    run_triton_fp8_block_scale_moe(**_make_inputs(SHAPES_BY_NAME[name]))

    assert seen == [block_size_m] * 3


@skip_unsupported
@pytest.mark.parametrize("shape", EP_SHAPES, ids=lambda s: s.name)
def test_ep_ranks_sum_to_bf16_reference(shape: MoeShape) -> None:
    """Each rank computes the pairs of other ranks' experts on its edge slots with
    a zero scale; the ranks' outputs must still add up to the whole MoE."""
    inputs = _make_inputs(shape)

    out_ref = _run_moe_bf16_reference(**inputs)
    out_fp8 = sum(
        run_triton_fp8_block_scale_moe(**_local_slot_inputs(inputs, EP_SIZE, ep_rank)).float()
        for ep_rank in range(EP_SIZE)
    )

    _assert_matches_reference(out_fp8.bfloat16(), out_ref, shape.name)


@skip_unsupported
def test_each_block_size_is_tuned_separately() -> None:
    """BLOCK_SIZE_M is in the autotune key, so that one tile height never runs
    the config tuned for the other."""
    for name in ("tiny", "tiny_prefill"):
        run_triton_fp8_block_scale_moe(**_make_inputs(SHAPES_BY_NAME[name]))

    tuned = {
        key[:3] for key in fused_moe_triton_fp8_block_scale._fused_moe_bf16act_fp8w_kernel.cache
    }
    hidden, intermediate = SHAPES_BY_NAME["tiny"].hidden, SHAPES_BY_NAME["tiny"].intermediate
    for n, k in ((2 * intermediate, hidden), (hidden, intermediate)):
        assert {(n, k, _BLOCK_SIZE_M), (n, k, _BLOCK_SIZE_M_LARGE)} <= tuned, (n, k, tuned)


def _prewarm_stub(intermediate: int, use_dp: bool, top_k: int = 2) -> types.SimpleNamespace:
    """The attributes ``prewarm_decode_kernels`` reads off the impl: 8 local
    experts, hidden 256, top_k 2 by default, and 4 attention-DP ranks when
    ``use_dp``."""
    num_local_experts, hidden = 8, 256
    return types.SimpleNamespace(
        w3_w1_weight=torch.empty(num_local_experts, 2 * intermediate, hidden),
        w2_weight=torch.empty(num_local_experts, hidden, intermediate),
        quant_scales=types.SimpleNamespace(fc_weight_scales=None, proj_weight_scales=None),
        routing_method=types.SimpleNamespace(top_k=top_k),
        use_dp=use_dp,
        parallel_size=4,
        activation_type=int(ActivationType.Swiglu),
        act_clamp=None,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("max_num_tokens", "use_dp", "token_counts"),
    [
        # 8 local experts at top_k 2 take the large tile above 256 tokens.
        (256, False, [1]),
        (257, False, [1, 257]),
        (4096, False, [1, 4096]),
        # Under attention DP a rank computes all 4 ranks' tokens.
        (64, True, [1]),
        (100, True, [1, 400]),
    ],
)
def test_prewarm_tunes_each_tile_height_once(
    max_num_tokens: int, use_dp: bool, token_counts: list[int], monkeypatch
) -> None:
    """Both GEMMs are tuned at every tile height a forward can reach, once per
    shape and tile height across layers."""
    calls = []
    monkeypatch.setattr(
        triton_impl, "run_triton_fp8_block_scale_moe", lambda x, *a, **kw: calls.append(x.shape[0])
    )
    monkeypatch.setattr(triton_impl, "_prewarmed_gemm_keys", set())
    prewarm = triton_impl.TrtllmTritonFp8BlockScalesImpl.prewarm_decode_kernels

    layer = _prewarm_stub(intermediate=512, use_dp=use_dp)
    assert prewarm(layer, max_num_tokens, False) == 2 * len(token_counts)
    assert calls == token_counts
    # Another layer of the same shapes is already tuned.
    assert prewarm(_prewarm_stub(intermediate=512, use_dp=use_dp), max_num_tokens, False) == 0
    # A layer of other shapes is not.
    assert prewarm(_prewarm_stub(intermediate=1024, use_dp=use_dp), max_num_tokens, False) == (
        2 * len(token_counts)
    )
    assert calls == token_counts * 2


@pytest.mark.cpu_only
def test_prewarm_tunes_each_top_k(monkeypatch) -> None:
    """top_k is a constexpr of the GEMM kernels, so a layer of the same shapes
    and another top_k is tuned again, at both tile heights."""
    calls = []
    monkeypatch.setattr(
        triton_impl, "run_triton_fp8_block_scale_moe", lambda x, *a, **kw: calls.append(x.shape[0])
    )
    monkeypatch.setattr(triton_impl, "_prewarmed_gemm_keys", set())
    prewarm = triton_impl.TrtllmTritonFp8BlockScalesImpl.prewarm_decode_kernels

    for top_k in (2, 1):
        layer = _prewarm_stub(intermediate=512, use_dp=False, top_k=top_k)
        assert prewarm(layer, 4096, False) == 4
        assert prewarm(layer, 4096, False) == 0
    # 4,096 tokens take the large tile at either top_k.
    assert calls == [1, 4096, 1, 4096]


@requires_cuda
@pytest.mark.parametrize("num_experts", [8, 60, 72, 256, 288])
def test_moe_align_block_size_matches_reference(num_experts: int) -> None:
    """Every expert gets a block-padded range of its own tokens, whatever the expert count.

    The alignment kernels do not depend on the architecture, so unlike the MoE
    tests above this runs on any CUDA GPU.
    """
    block_size = 16
    g = torch.Generator(device="cuda").manual_seed(0)
    topk_ids = torch.randint(0, num_experts, (64, 8), device="cuda", generator=g)

    sorted_ids, expert_ids, num_post_pad = moe_align_block_size(topk_ids, block_size, num_experts)

    flat_ids = topk_ids.flatten()
    counts = torch.bincount(flat_ids, minlength=num_experts)
    padded = (counts + block_size - 1) // block_size * block_size
    offsets = torch.cumsum(padded, dim=0) - padded
    assert num_post_pad.item() == padded.sum().item()

    expected_expert_ids = torch.repeat_interleave(
        torch.arange(num_experts, dtype=torch.int32, device="cuda"), padded // block_size
    )
    torch.testing.assert_close(expert_ids[: expected_expert_ids.numel()], expected_expert_ids)

    for expert in range(num_experts):
        start, count = offsets[expert].item(), counts[expert].item()
        end = start + padded[expert].item()
        expected_tokens = torch.nonzero(flat_ids == expert).flatten().to(torch.int32)
        torch.testing.assert_close(sorted_ids[start : start + count].sort().values, expected_tokens)
        # Padding slots hold the one-past-the-end token index.
        assert (sorted_ids[start + count : end] == flat_ids.numel()).all()

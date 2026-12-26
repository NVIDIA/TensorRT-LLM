# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Differential correctness tests for DeepGemm's fused expand/quant and gather/finalize.

The DeepGemm pre-GEMM pipeline used to be::

    moe_permute_op(...)  # writes the expanded buffer
    masked_index_copy_group_quant_fp8(expanded)  # re-reads it, group-quants FP8

``fused_expand_group_quant_fp8`` collapses both: instead of re-reading the
expanded (topk-materialized) buffer, it reads the *compact* source activations
directly via the permutation map, re-deriving the source row analytically
(``source_row = perm_to_unperm[i] % num_source_tokens``), and applies the
identical group-wise FP8 quantization.

Because the eliminated "expand" step is a pure data copy (no arithmetic) and the
new kernel runs the exact same quant op-sequence over the same input group, the
result is **bit-identical** -- there is no floating-point reordering, and the
outputs are FP8 bytes + packed int32 scales, so there is no FMA/rounding
ambiguity. The expand/quant test checks both outputs for exact equality.

To make the "expanded buffer == compact source, reordered" invariant exact, the
source ``x`` is **fp32**: ``moe_permute_op`` produces an fp32 expanded buffer, so
the old kernel (reading the fp32 expanded buffer) and the new kernel (reading
fp32 ``x``) load identical values. This is precisely the off-by-one-prone index
encoding the kernel relies on (``unpermuted_idx = k_rank * num_tokens +
token_id``, k_rank slow), so the test directly guards it against the real maps.

After GEMM, the unfused path gathers the expert output into a buffer and calls
``moe_finalize_scale_op`` to weight and reduce it. ``triton_fused_gather_finalize``
reads the expert output directly. The test compares their BF16 outputs with
``rtol=atol=1e-2`` to allow for differences in multiply-add rounding.

Run as::

    pytest tests/unittest/_torch/moe/impls/test_deepgemm_cuda_grouped_gemm.py -v
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm.*)
from tensorrt_llm._torch.moe.core.deepgemm_fp8_block_scales import (
    fused_expand_group_quant_fp8,
    preprocess_after_permute,
    triton_fused_gather_finalize,
)
from tensorrt_llm._torch.moe.fused_moe.fused_moe_deepgemm import (
    masked_index_copy_group_quant_fp8,
    triton_masked_index_gather,
)
from tensorrt_llm._utils import get_sm_version

skip_unsupported = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() < 90,
    reason="Requires CUDA SM90+ (DeepGemm MoE kernels)",
)

GROUP_SIZE = 128


@dataclass(frozen=True)
class DeepGemmShape:
    name: str
    num_rows: int
    hidden: int
    num_experts: int
    top_k: int


# Anchors mirror the PR-2 microbench sweep (study-plan note): the model anchor
# (32 x 8 x 4096 x 128), the small corner, and a medium batch. ``hidden`` is a
# multiple of the 128 quant group size (required by both kernels).
def _shapes(single_token: DeepGemmShape) -> list[DeepGemmShape]:
    return [
        DeepGemmShape("anchor", num_rows=32, hidden=4096, num_experts=128, top_k=8),
        DeepGemmShape("anchor_h7168", num_rows=32, hidden=7168, num_experts=128, top_k=8),
        single_token,
        DeepGemmShape("medium_batch", num_rows=64, hidden=7168, num_experts=128, top_k=8),
        DeepGemmShape("topk4", num_rows=16, hidden=4096, num_experts=64, top_k=4),
    ]


EXPAND_QUANT_SHAPES = _shapes(
    DeepGemmShape("small", num_rows=1, hidden=512, num_experts=8, top_k=4)
)
GATHER_FINALIZE_SHAPES = _shapes(
    DeepGemmShape("single_token", num_rows=1, hidden=512, num_experts=64, top_k=4)
)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align(a: int, b: int) -> int:
    return _ceil_div(a, b) * b


def _alloc_outputs(num_experts: int, m_max: int, hidden: int, *, device: str):
    """Allocate the (output_q, output_s) buffer pair the way DeepGemm forward()
    does, zero-initialized so untouched padding compares equal across runs."""
    output_q = torch.zeros((num_experts, m_max, hidden), dtype=torch.float8_e4m3fn, device=device)
    m_padded = _align(m_max, 4)
    scale_k = _ceil_div(hidden, GROUP_SIZE)
    scale_k_padded = _align(scale_k, 4)
    output_s = torch.zeros(
        (num_experts, scale_k_padded // 4, m_padded), dtype=torch.int32, device=device
    )
    return output_q, output_s


@skip_unsupported
def test_skip_data_expand_omits_unused_outputs() -> None:
    num_rows, hidden, num_experts, top_k = 4, 512, 8, 4
    x = torch.randn((num_rows, hidden), device="cuda", dtype=torch.float32)
    token_selected_experts = torch.arange(top_k, device="cuda", dtype=torch.int32).repeat(
        num_rows, 1
    )
    token_final_scales = torch.full(
        (num_rows, top_k), 1.0 / top_k, device="cuda", dtype=torch.float32
    )

    outputs = torch.ops.trtllm.moe_permute_op(
        x,
        token_selected_experts,
        token_final_scales,
        None,
        None,
        None,
        input_sf=None,
        num_experts_on_rank=num_experts,
        tp_size=1,
        tp_rank=0,
        ep_size=1,
        ep_rank=0,
        cluster_size=1,
        cluster_rank=0,
        min_latency_mode=False,
        use_fp8_block_scaling=False,
        skip_data_expand=True,
    )

    permuted_row_to_unpermuted_row_tensor = outputs[0]
    permuted_data_tensor = outputs[2]
    permuted_token_final_scales_tensor = outputs[4]
    assert permuted_row_to_unpermuted_row_tensor.numel() == num_rows * top_k
    assert permuted_data_tensor.shape == (0, hidden)
    assert permuted_token_final_scales_tensor.shape == (0,)


@skip_unsupported
@pytest.mark.parametrize("shape", EXPAND_QUANT_SHAPES, ids=lambda s: s.name)
def test_fused_expand_quant_matches_unfused(shape: DeepGemmShape) -> None:
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(1234)

    num_rows = shape.num_rows
    hidden = shape.hidden
    num_experts = shape.num_experts
    top_k = shape.top_k

    tp_size, tp_rank, ep_size, ep_rank = 1, 0, 1, 0
    cluster_size, cluster_rank = 1, 0
    num_experts_per_node = num_experts

    token_selected_experts, token_final_scales = _make_routing(
        num_rows, num_experts, top_k, device=device, generator=gen
    )

    # fp32 source: makes the expanded buffer an exact copy of x, so the old and
    # new kernels read bit-identical values (see module docstring).
    x = torch.randn((num_rows, hidden), device=device, dtype=torch.float32, generator=gen)

    # Real permutation maps. skip_data_expand defaults to False here, so the
    # expanded buffer (permuted_data_tensor) IS populated -- it is the input the
    # old (baseline) kernel reads from.
    (
        permuted_row_to_unpermuted_row_tensor,
        _permuted_token_selected_experts_tensor,
        permuted_data_tensor,
        expert_first_token_offset_tensor,
        _permuted_token_final_scales_tensor,
        _unpermuted_row_to_permuted_row_tensor,
    ) = torch.ops.trtllm.moe_permute_op(
        x,
        token_selected_experts,
        token_final_scales,
        None,  # fc1_expert_weights
        None,  # fc2_expert_weights
        None,  # quant_scales
        input_sf=None,
        num_experts_on_rank=num_experts_per_node,
        tp_size=tp_size,
        tp_rank=tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        cluster_size=cluster_size,
        cluster_rank=cluster_rank,
        min_latency_mode=False,
        use_fp8_block_scaling=False,
    )

    num_expanded = num_rows * top_k
    assert permuted_data_tensor.shape[0] == num_expanded
    # The expanded buffer must equal x reordered for the bit-exact premise to
    # hold; moe_permute_op produces it in fp32.
    assert permuted_data_tensor.dtype == torch.float32

    _masked_m, token_to_expert_map = preprocess_after_permute(
        expert_first_token_offset_tensor, permuted_data_tensor.shape[0]
    )

    m_max = _align(num_rows, 128)

    # ---- Old path: quantize from the pre-expanded buffer ----
    out_q_old, out_s_old = _alloc_outputs(num_experts, m_max, hidden, device=device)
    masked_index_copy_group_quant_fp8(
        out_q_old,
        out_s_old,
        permuted_data_tensor,
        expert_first_token_offset_tensor,
        token_to_expert_map,
        group_size=GROUP_SIZE,
    )

    # ---- New path: fused expand + quant, reading x via the perm map ----
    out_q_new, out_s_new = _alloc_outputs(num_experts, m_max, hidden, device=device)
    fused_expand_group_quant_fp8(
        out_q_new,
        out_s_new,
        x,
        permuted_row_to_unpermuted_row_tensor,
        expert_first_token_offset_tensor,
        token_to_expert_map,
        experts_per_token=top_k,
        group_size=GROUP_SIZE,
    )

    # Strict bit-exact: FP8 quantized bytes and packed int32 scales must match
    # exactly. Compare FP8 via its int8 byte view (torch.equal does not operate
    # on float8 dtypes directly).
    q_equal = torch.equal(out_q_old.view(torch.int8), out_q_new.view(torch.int8))
    s_equal = torch.equal(out_s_old, out_s_new)
    if not (q_equal and s_equal):
        q_mismatch = (out_q_old.view(torch.int8) != out_q_new.view(torch.int8)).sum().item()
        s_mismatch = (out_s_old != out_s_new).sum().item()
        pytest.fail(
            f"[{shape.name}] fused expand+quant differs from baseline: "
            f"{q_mismatch} FP8 byte mismatches, "
            f"{s_mismatch} int32 scale mismatches"
        )


def _make_routing(
    num_rows: int, num_experts: int, top_k: int, *, device: str, generator: torch.Generator
):
    """Synthesize a valid (token_selected_experts, token_final_scales) pair.

    Each row selects ``top_k`` *distinct* experts (top-k never repeats an
    expert), with positive routing weights that sum to one per row.
    """
    logits = torch.randn(
        (num_rows, num_experts), device=device, dtype=torch.float32, generator=generator
    )
    topk_vals, topk_ids = logits.topk(top_k, dim=-1)
    token_selected_experts = topk_ids.to(torch.int32)
    token_final_scales = torch.softmax(topk_vals, dim=-1).to(torch.float32)
    return token_selected_experts, token_final_scales


@skip_unsupported
@pytest.mark.parametrize("shape", GATHER_FINALIZE_SHAPES, ids=lambda s: s.name)
def test_fused_gather_finalize_matches_unfused(shape: DeepGemmShape) -> None:
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(1234)

    num_rows = shape.num_rows
    hidden = shape.hidden
    num_experts = shape.num_experts
    top_k = shape.top_k

    # Single-rank configuration: every expert is local to this node.
    tp_size, tp_rank, ep_size, ep_rank = 1, 0, 1, 0
    cluster_size, cluster_rank = 1, 0
    num_experts_per_node = num_experts

    token_selected_experts, token_final_scales = _make_routing(
        num_rows, num_experts, top_k, device=device, generator=gen
    )

    # Driver activations for the permutation. Only the maps are consumed below;
    # the expert GEMM output ``h3`` is synthesized independently.
    x = torch.randn((num_rows, hidden), device=device, dtype=torch.bfloat16, generator=gen)

    # Real permutation maps (self-consistent by construction).
    (
        permuted_row_to_unpermuted_row_tensor,
        _permuted_token_selected_experts_tensor,
        permuted_data_tensor,
        expert_first_token_offset_tensor,
        _permuted_token_final_scales_tensor,
        unpermuted_row_to_permuted_row_tensor,
    ) = torch.ops.trtllm.moe_permute_op(
        x,
        token_selected_experts,
        token_final_scales,
        None,  # fc1_expert_weights
        None,  # fc2_expert_weights
        None,  # quant_scales
        input_sf=None,
        num_experts_on_rank=num_experts_per_node,
        tp_size=tp_size,
        tp_rank=tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        cluster_size=cluster_size,
        cluster_rank=cluster_rank,
        min_latency_mode=False,
        use_fp8_block_scaling=True,
    )

    num_expanded = num_rows * top_k
    assert permuted_data_tensor.shape[0] == num_expanded

    _masked_m, token_to_expert_map = preprocess_after_permute(
        expert_first_token_offset_tensor, permuted_data_tensor.shape[0]
    )

    # Synthesize the expert GEMM output h3: [num_experts, max_tokens_per_expert,
    # hidden]. At most ``num_rows`` tokens can route to any single expert (top-k
    # picks distinct experts per token), so an m_max of align(num_rows, 128)
    # safely bounds the per-expert column dimension, matching forward().
    m_max = ((num_rows + 127) // 128) * 128
    h3 = torch.randn(
        (num_experts, m_max, hidden), device=device, dtype=torch.bfloat16, generator=gen
    )

    # ---- Old path: gather into permuted_data, then finalize-scale ----
    gather_out = torch.empty((num_expanded, hidden), device=device, dtype=h3.dtype)
    triton_masked_index_gather(
        gather_out, h3, expert_first_token_offset_tensor, token_to_expert_map
    )
    out_unfused = torch.ops.trtllm.moe_finalize_scale_op(
        gather_out,
        None,  # biases
        token_final_scales,
        unpermuted_row_to_permuted_row_tensor,
        permuted_row_to_unpermuted_row_tensor,
        token_selected_experts,
        expert_first_token_offset_tensor,
        False,  # enable_alltoall
        num_rows,
        hidden,  # (possibly padded) hidden_size
        hidden,  # unpadded hidden size (no padding in this test)
        top_k,
        num_experts_per_node,
        tp_size,
        tp_rank,
        ep_size,
        ep_rank,
    )

    # ---- New path: single fused kernel reading h3 directly ----
    out_fused = triton_fused_gather_finalize(
        h3=h3,
        token_final_scales=token_final_scales,
        unpermuted_row_to_permuted_row=unpermuted_row_to_permuted_row_tensor,
        token_to_expert_map=token_to_expert_map,
        expert_first_token_offset=expert_first_token_offset_tensor,
        token_selected_experts=token_selected_experts,
        num_rows=num_rows,
        hidden_size=hidden,
        unpadded_hidden_size=hidden,
        experts_per_token=top_k,
        num_experts_per_node=num_experts_per_node,
        ep_rank=ep_rank,
    )

    assert out_fused.shape == out_unfused.shape == (num_rows, hidden)
    assert out_fused.dtype == out_unfused.dtype == torch.bfloat16

    # Report bit-exactness (documents the PR claim) without gating on it.
    bitwise_equal = torch.equal(out_fused, out_unfused)
    max_abs_diff = (out_fused.float() - out_unfused.float()).abs().max().item()
    print(f"[{shape.name}] bitwise_equal={bitwise_equal} max_abs_diff={max_abs_diff:.3e}")

    # Committed gate: tight tolerance (robust across FMA-contraction differences
    # between the Triton and nvcc backends).
    torch.testing.assert_close(out_fused, out_unfused, rtol=1e-2, atol=1e-2)


@skip_unsupported
def test_fused_gather_and_expand_large_dispatch_offsets() -> None:
    """Exercise both sides of the signed int32 element limit in a padded dispatch."""
    hidden = 7168
    # The first live row straddles 2**31 at column 1024. The second starts
    # rank 37's region in a dispatch with 8192 rows per rank.
    live_rows = [2**31 // hidden, 37 * 8192]
    num_rows = live_rows[-1] + 2
    selected = torch.full((num_rows, 1), -1, dtype=torch.int32, device="cuda")
    selected[live_rows] = 0
    inverse = torch.full((num_rows,), -1, dtype=torch.int32, device="cuda")
    inverse[live_rows] = torch.arange(2, dtype=torch.int32, device="cuda")
    offsets = torch.tensor([0, 2], dtype=torch.int64, device="cuda")
    expert_map = torch.zeros(2, dtype=torch.int64, device="cuda")
    # Magnitudes of 256 give a power-of-two FP8 scale of exactly one.
    h3 = torch.full((1, 2, hidden), 256, dtype=torch.bfloat16, device="cuda")
    h3[0, 1].neg_()
    dispatch = triton_fused_gather_finalize(
        h3=h3,
        token_final_scales=torch.ones((num_rows, 1), dtype=torch.float32, device="cuda"),
        unpermuted_row_to_permuted_row=inverse,
        token_to_expert_map=expert_map,
        expert_first_token_offset=offsets,
        token_selected_experts=selected,
        num_rows=num_rows,
        hidden_size=hidden,
        unpadded_hidden_size=hidden,
        experts_per_token=1,
        num_experts_per_node=1,
        ep_rank=0,
    )
    torch.testing.assert_close(dispatch[live_rows], h3[0], rtol=0, atol=0)
    assert torch.count_nonzero(dispatch[-1]) == 0

    # Reuse the large output as the expand input to keep one dispatch buffer live.
    out_q, out_s = _alloc_outputs(1, 4, hidden, device="cuda")
    fused_expand_group_quant_fp8(
        out_q,
        out_s,
        dispatch,
        torch.tensor(live_rows, dtype=torch.int32, device="cuda"),
        offsets,
        expert_map,
        experts_per_token=1,
        group_size=GROUP_SIZE,
    )
    torch.testing.assert_close(out_q[0, :2].bfloat16(), h3[0], rtol=0, atol=0)


@pytest.mark.no_xdist
@skip_unsupported
def test_deepgemm_moe_triton_kernels_int64_offsets() -> None:
    """Guard against int32 offset overflow in expert and source/token addressing."""
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 9 * (1024**3):
        pytest.skip("Requires at least 9 GiB free GPU memory")

    device = "cuda"
    num_experts, col_size, dim_size = 32, 10240, 7168  # 2,348,810,240 > INT32_MAX
    expert_id = 30  # idx = 307200 -> idx * dim_size = 2,202,009,600 > INT32_MAX
    large_src_row = expert_id * col_size  # 307200

    # 1. Large destination expert offset on both fused and unfused quant kernels
    src = torch.full((1, dim_size), 2.0, dtype=torch.bfloat16, device=device)
    perm_to_unperm = torch.tensor([0], dtype=torch.int32, device=device)
    start_offsets = torch.zeros(num_experts + 1, dtype=torch.int32, device=device)
    start_offsets[expert_id + 1 :] = 1
    row_indices = torch.tensor([expert_id], dtype=torch.int32, device=device)

    out_q, out_s = _alloc_outputs(num_experts, col_size, dim_size, device=device)
    out_s_fused = fused_expand_group_quant_fp8(
        out_q,
        out_s,
        src,
        perm_to_unperm,
        start_offsets,
        row_indices,
        experts_per_token=1,
        group_size=GROUP_SIZE,
    )
    fused_q_row = out_q[expert_id, 0].view(torch.int8).clone()
    fused_s_row = out_s_fused[expert_id, 0].clone()
    assert out_q[expert_id, 0].float().min().item() > 0.0

    out_q[expert_id, 0].zero_()
    out_s[expert_id, :, 0].zero_()
    out_s_unfused = masked_index_copy_group_quant_fp8(
        out_q,
        out_s,
        src,
        start_offsets,
        row_indices,
        group_size=GROUP_SIZE,
    )
    assert torch.equal(fused_q_row, out_q[expert_id, 0].view(torch.int8))
    assert torch.equal(fused_s_row, out_s_unfused[expert_id, 0])
    del out_s_fused, out_s_unfused

    # 2. Large source/token input offset (> INT32_MAX) on both quant kernels,
    # reusing h3 as both the 2D source tensor and the 3D gather buffer.
    ref_src = torch.full((1, dim_size), 3.5, dtype=torch.bfloat16, device=device)
    ref_q_buf, ref_s_buf = _alloc_outputs(1, 4, dim_size, device=device)
    ref_s_res = masked_index_copy_group_quant_fp8(
        ref_q_buf,
        ref_s_buf,
        ref_src,
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        group_size=GROUP_SIZE,
    )
    ref_q_row = ref_q_buf[0, 0].view(torch.int8).clone()
    ref_s_row = ref_s_res[0, 0].clone()

    h3 = torch.zeros((num_experts, col_size, dim_size), dtype=torch.bfloat16, device=device)
    h3[expert_id, 0, :] = 3.5
    src_big = h3.view(-1, dim_size)[: large_src_row + 1]

    # 2a. Fused kernel: expert 0 output (offset 0), source_row * dim_size = 307200 * 7168 > INT32_MAX
    small_q, small_s = _alloc_outputs(1, 4, dim_size, device=device)
    small_s_res = fused_expand_group_quant_fp8(
        small_q,
        small_s,
        src_big,
        torch.tensor([large_src_row], dtype=torch.int32, device=device),
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        experts_per_token=1,
        group_size=GROUP_SIZE,
    )
    assert torch.equal(small_q[0, 0].view(torch.int8), ref_q_row)
    assert torch.equal(small_s_res[0, 0], ref_s_row)
    del small_q, small_s, small_s_res, ref_q_buf, ref_s_buf, ref_s_res

    # 2b. Unfused kernel: token_index * dim_size = 307200 * 7168 > INT32_MAX reading from src_big
    out_q[expert_id, 0].zero_()
    out_s[expert_id, :, 0].zero_()
    full_starts = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    full_starts[: expert_id + 1] = torch.arange(
        0, large_src_row + 1, col_size, dtype=torch.int32, device=device
    )
    full_starts[expert_id + 1 :] = large_src_row + 1
    full_row_indices = torch.cat(
        [
            torch.arange(expert_id, dtype=torch.int32, device=device).repeat_interleave(col_size),
            torch.tensor([expert_id], dtype=torch.int32, device=device),
        ]
    )
    out_s_high = masked_index_copy_group_quant_fp8(
        out_q,
        out_s,
        src_big,
        full_starts,
        full_row_indices,
        group_size=GROUP_SIZE,
    )
    assert torch.equal(out_q[expert_id, 0].view(torch.int8), ref_q_row)
    assert torch.equal(out_s_high[expert_id, 0], ref_s_row)
    del out_s, out_s_high, src_big

    # 3. Large expert offset on gather and fused gather-finalize kernels
    gather_out = torch.empty((1, dim_size), dtype=torch.bfloat16, device=device)
    triton_masked_index_gather(gather_out, h3, start_offsets, row_indices)
    torch.testing.assert_close(gather_out, torch.full_like(gather_out, 3.5))

    out_fin = triton_fused_gather_finalize(
        h3=h3,
        token_final_scales=torch.tensor([[0.5]], dtype=torch.float32, device=device),
        unpermuted_row_to_permuted_row=torch.tensor([0], dtype=torch.int32, device=device),
        token_to_expert_map=row_indices,
        expert_first_token_offset=start_offsets,
        token_selected_experts=torch.tensor([[expert_id]], dtype=torch.int32, device=device),
        num_rows=1,
        hidden_size=dim_size,
        unpadded_hidden_size=dim_size,
        experts_per_token=1,
        num_experts_per_node=num_experts,
        ep_rank=0,
    )
    torch.testing.assert_close(out_fin, torch.full_like(out_fin, 1.75))

    # 4. Large output token offset (pid * dim_size > INT32_MAX) on unfused gather
    del h3, gather_out, out_fin
    torch.cuda.empty_cache()
    gather_out_big = torch.zeros(
        (large_src_row + 1, dim_size), dtype=torch.float8_e4m3fn, device=device
    )
    triton_masked_index_gather(gather_out_big, out_q, full_starts, full_row_indices)
    assert torch.equal(gather_out_big[large_src_row].view(torch.int8), ref_q_row)

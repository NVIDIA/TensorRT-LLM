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
from transformers.configuration_utils import PretrainedConfig

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm.*)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.core.deepgemm_fp8_block_scales import (
    fused_expand_group_quant_fp8,
    preprocess_after_permute,
    triton_fused_gather_finalize,
)
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
from tensorrt_llm._torch.moe.fused_moe.configurable_moe import ConfigurableMoE
from tensorrt_llm._torch.moe.fused_moe.create_moe import create_moe
from tensorrt_llm._torch.moe.fused_moe.fused_moe_deepgemm import (
    DeepGemmFusedMoE,
    masked_index_copy_group_quant_fp8,
    triton_masked_index_gather,
)
from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.quantization.utils.fp8_utils import inverse_transform_sf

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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Scratch is allocated on CUDA")
def test_overlapping_chunks_have_independent_scratch(monkeypatch) -> None:
    from tensorrt_llm._torch.memory_buffer_utils import Buffers

    backend = DeepGemmFusedMoE.__new__(DeepGemmFusedMoE)
    backend.hidden_size = backend.intermediate_size_per_partition = 128
    backend.expert_size_per_partition = 1
    monkeypatch.setattr(DeepGemmFusedMoE, "buffers", Buffers())
    first, second = backend.get_workspaces([1, 1])
    again = backend.get_workspaces([1, 1])
    for key in first:
        assert first[key].data_ptr() != second[key].data_ptr()
        assert first[key].data_ptr() == again[0][key].data_ptr()
        assert second[key].data_ptr() == again[1][key].data_ptr()


def _checkpoint(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    checkpoint = {}
    for expert in range(8):
        for proj in ("w1", "w2", "w3"):
            name = f"{expert}.{proj}"
            weight = torch.randn((512, 512), device="cuda", generator=generator)
            checkpoint[f"{name}.weight"] = weight.to(torch.float8_e4m3fn)
            checkpoint[f"{name}.weight_scale_inv"] = (
                torch.rand((4, 4), device="cuda", generator=generator) + 0.5
            ) / 32
    return checkpoint


def _loaded_layer(
    checkpoint: dict[str, torch.Tensor],
    dtype: torch.dtype,
    mode: MoEWeightLoadingMode = MoEWeightLoadingMode.VANILLA,
    *,
    mapping: Mapping | None = None,
) -> ConfigurableMoE:
    with torch.device("cuda"):
        moe = create_moe(
            routing_method=RenormalizeMoeRoutingMethod(top_k=2),
            num_experts=8,
            hidden_size=512,
            intermediate_size=512,
            dtype=dtype,
            weight_loading_mode=mode,
            model_config=ModelConfig(
                pretrained_config=PretrainedConfig(),
                mapping=mapping or Mapping(),
                # Load each TP shard on one GPU without a collective workspace.
                allreduce_strategy=AllReduceStrategy.NCCL,
                moe_backend="DEEPGEMM",
                quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
            ),
            allow_backend_degradation=False,
        )
    assert isinstance(moe, ConfigurableMoE) and isinstance(moe.backend, DeepGemmFusedMoE)
    moe.load_weights([checkpoint])
    moe.post_load_weights()
    return moe


def _assert_packed_equal(moe: ConfigurableMoE, fresh: ConfigurableMoE) -> None:
    for name, param in fresh.backend.named_parameters():
        actual = moe.backend.get_parameter(name)
        if param.dtype == torch.float8_e4m3fn:
            actual, param = actual.view(torch.uint8), param.view(torch.uint8)
        assert torch.equal(actual, param), name


requires_deepgemm = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="DeepGEMM FP8 block scales require SM100, SM103 or SM107",
)


def _assert_output_matches_fake(
    moe: ConfigurableMoE, x: torch.Tensor, logits: torch.Tensor, output: torch.Tensor
) -> None:
    fake = moe.forward_fake(x, logits)
    assert isinstance(fake, torch.Tensor)
    assert output.dtype == fake.dtype == x.dtype
    assert output.shape == fake.shape == x.shape
    assert torch.isfinite(output).all()


@requires_deepgemm
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_deepgemm_output_dtype_matches_fake(dtype: torch.dtype) -> None:
    moe = _loaded_layer(_checkpoint(1), dtype)
    x = torch.randn((8, 512), device="cuda", dtype=dtype)
    logits = torch.randn((8, 8), device="cuda", dtype=torch.float32)
    _assert_output_matches_fake(moe, x, logits, moe(x, logits))


@requires_deepgemm
def test_deepgemm_partial_refit_keeps_untouched_experts_and_graph() -> None:
    from _torch.moe.moe_test_utils import refit_moe_in_buckets

    initial, changed = _checkpoint(2), _checkpoint(3)
    moe = _loaded_layer(initial, torch.bfloat16)
    x = torch.randn((8, 512), device="cuda", dtype=torch.bfloat16)
    logits = torch.eye(8, device="cuda", dtype=torch.float32)
    addresses = {name: p.data_ptr() for name, p in moe.backend.named_parameters()}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        before = moe(x, logits)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = moe(x, logits)
    torch.cuda.current_stream().wait_stream(stream)
    _assert_output_matches_fake(moe, x, logits, before)

    expected = dict(initial)
    fresh = None
    target = before
    for prefixes in (("0.w2.",), ("1.w1.", "2.w3."), ()):
        update = {key: val for key, val in changed.items() if key.startswith(prefixes)}
        # Deliver weights before scales and never touch the other experts.
        refit_moe_in_buckets(moe, [{key: value} for key, value in update.items()])
        assert {name: p.data_ptr() for name, p in moe.backend.named_parameters()} == addresses
        # The empty refit must preserve the last full load and its output.
        if update:
            expected.update(update)
            fresh = _loaded_layer(expected, torch.bfloat16)
            previous, target = target, fresh(x, logits)
            assert not torch.equal(previous, target)
        assert fresh is not None
        _assert_packed_equal(moe, fresh)
        torch.testing.assert_close(moe(x, logits), target, rtol=0, atol=0)
        graph.replay()
        torch.testing.assert_close(output, target, rtol=0, atol=0)

    with pytest.raises(ValueError, match="0.w1.weight_scale_inv"):
        refit_moe_in_buckets(moe, [{"0.w1.weight": changed["0.w1.weight"]}])


def _fuse_checkpoint(checkpoint: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    fused = {}
    for name, projections in (("gate_up_proj", ("w1", "w3")), ("down_proj", ("w2",))):
        for suffix, out in (("weight", ""), ("weight_scale_inv", "_weight_scale")):
            fused[name + out] = torch.stack(
                [
                    torch.cat([checkpoint[f"{i}.{p}.{suffix}"] for p in projections]).T
                    for i in range(8)
                ]
            )
    return fused


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize(
    "intermediate_size,projection,scale_shape,error",
    [
        (384, "gate_up_proj", (1, 2, 6), "intermediate_size"),
        (512, "gate_up_proj", (1, 2, 6), "gate_up_proj_weight_scale"),
        (512, "gate_up_proj", (1, 1, 8), "gate_up_proj_weight_scale"),
        (512, "down_proj", (1, 1, 2), "down_proj_weight_scale"),
    ],
)
def test_deepgemm_fused_gate_up_rejects_invalid_scales_before_copy(
    tp_rank: int,
    intermediate_size: int,
    projection: str,
    scale_shape: tuple[int, int, int],
    error: str,
) -> None:
    backend = DeepGemmFusedMoE(
        routing_method=RenormalizeMoeRoutingMethod(top_k=1),
        num_experts=1,
        hidden_size=256,
        intermediate_size=intermediate_size,
        dtype=torch.bfloat16,
        weight_loading_mode=MoEWeightLoadingMode.FUSED_GATE_UP_PROJ,
        model_config=ModelConfig(
            mapping=Mapping(world_size=2, tp_size=2, rank=tp_rank),
            quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
        ),
    )
    if projection == "down_proj":
        weight_shape = (1, intermediate_size, 256)
        target = backend.get_parameter("w2_weight")
    else:
        weight_shape = (1, 256, 2 * intermediate_size)
        target = backend.get_parameter("w3_w1_weight")
    target.view(torch.uint8).zero_()
    bucket = {
        projection: torch.ones(weight_shape).to(torch.float8_e4m3fn),
        f"{projection}_weight_scale": torch.ones(scale_shape),
    }
    with pytest.raises(ValueError, match=error):
        backend.load_weights([bucket], allow_partial_loading=True)
    assert target.view(torch.uint8).count_nonzero() == 0


@requires_deepgemm
@pytest.mark.parametrize(
    "tp_size,tp_rank,scale_first", [(1, 0, False), (2, 0, False), (2, 1, False), (2, 1, True)]
)
def test_deepgemm_fused_refit_gate_up(tp_size: int, tp_rank: int, scale_first: bool) -> None:
    from _torch.moe.moe_test_utils import refit_moe_in_buckets

    mapping = Mapping(world_size=tp_size, tp_size=tp_size, rank=tp_rank)
    initial, changed = _checkpoint(6), _checkpoint(7)
    moe = _loaded_layer(
        _fuse_checkpoint(initial),
        torch.bfloat16,
        MoEWeightLoadingMode.FUSED_GATE_UP_PROJ,
        mapping=mapping,
    )
    _assert_packed_equal(moe, _loaded_layer(initial, torch.bfloat16, mapping=mapping))

    # Use powers of two so that resmoothing preserves the dequantized values exactly.
    rows = torch.tensor([1.0, 2.0, 4.0, 8.0], device="cuda")
    for proj, weight, scales in (("w1", 1.0, rows), ("w3", 2.0, 16 * rows)):
        changed[f"0.{proj}.weight"] = torch.full((512, 512), weight, device="cuda").to(
            torch.float8_e4m3fn
        )
        changed[f"0.{proj}.weight_scale_inv"].copy_(scales[:, None])
    fused = _fuse_checkpoint(changed)
    buckets = [
        {"gate_up_proj": fused["gate_up_proj"]},
        {"gate_up_proj_weight_scale": fused["gate_up_proj_weight_scale"]},
    ]
    refit_moe_in_buckets(moe, buckets[::-1] if scale_first else buckets)
    expected = {k: v if ".w2." in k else changed[k] for k, v in initial.items()}
    _assert_packed_equal(moe, _loaded_layer(expected, torch.bfloat16, mapping=mapping))

    # Both formats share the shard copy. Check [up, gate] independently of that code.
    fc1 = moe.backend.get_parameter("w3_w1_weight")[0]
    packed = moe.backend.get_parameter("w3_w1_weight_scaling_factor")[0]
    sf = inverse_transform_sf(packed, mn=fc1.shape[0], k=fc1.shape[1])
    actual = fc1[::GROUP_SIZE, 0].float() * sf[:, 0]
    local = rows.chunk(tp_size)[tp_rank]
    torch.testing.assert_close(actual, torch.cat([32 * local, local]), rtol=0, atol=0)


@requires_deepgemm
def test_deepgemm_fused_refit_down_only() -> None:
    from _torch.moe.moe_test_utils import refit_moe_in_buckets

    mode = MoEWeightLoadingMode.FUSED_GATE_UP_PROJ
    initial = _fuse_checkpoint(_checkpoint(4))
    changed = {
        k: v for k, v in _fuse_checkpoint(_checkpoint(5)).items() if k.startswith("down_proj")
    }
    moe = _loaded_layer(initial, torch.bfloat16, mode)
    fresh = _loaded_layer({**initial, **changed}, torch.bfloat16, mode)
    refit_moe_in_buckets(moe, [changed])
    _assert_packed_equal(moe, fresh)

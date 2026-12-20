# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TRTLLM-Gen BF16 EPLB host and slot layouts, NVFP4 packing and kernel scales."""

from unittest.mock import patch

import pytest
import torch
from _torch.moe.impls.trtllm_trtllm_gen_fused_moe.test_nvfp4_helpers import (
    NVFP4_BLOCK_SIZE,
    PACKING_LAYOUTS,
    ExpertOperands,
    raw_operands,
    reference_fc1_rows,
    reference_pack,
)
from _torch.moe.moe_test_utils import make_nvfp4_alpha_module, nvfp4_expert_scales
from torch import nn

from tensorrt_llm._torch.moe.core.trtllm_gen import nvfp4, row_permutation
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    BF16TRTLLMGenFusedMoEMethod,
    NVFP4TRTLLMGenFusedMoEBaseMethod,
    W4A8NVFP4FP8TRTLLMGenFusedMoEMethod,
    trtllmgen_maybe_get_cached_w2_permute_indices,
    trtllmgen_maybe_get_cached_w3_w1_permute_indices,
)
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

pytestmark = pytest.mark.cpu_only


# EPLB host copies must match the shuffled BlockMajorK device slots.
# The w3/w1 row permutation depends on whether the activation is gated.

HOST_NUM_EXPERTS = 2
HOST_HIDDEN_SIZE = 128
HOST_INTERMEDIATE_SIZE = 128
BLOCK_K = BF16TRTLLMGenFusedMoEMethod.block_k
# The epilogue tile BF16TRTLLMGenFusedMoEMethod derives its row shuffle with.
EPILOGUE_TILE_M = 128


def _expert_stacks(num_experts: int, seed: int = 0, gated: bool = True):
    """Expert stacks in the checkpoint's MajorK: w3/w1 ``[E, (2 if gated else 1) * I, H]``
    and w2 ``[E, H, I]``."""
    generator = torch.Generator().manual_seed(seed)
    fc1_rows = (2 if gated else 1) * HOST_INTERMEDIATE_SIZE
    w3_w1 = torch.randn(num_experts, fc1_rows, HOST_HIDDEN_SIZE, generator=generator).to(
        torch.bfloat16
    )
    w2 = torch.randn(num_experts, HOST_HIDDEN_SIZE, HOST_INTERMEDIATE_SIZE, generator=generator).to(
        torch.bfloat16
    )
    return w3_w1, w2


def _make_host_copy_module(w3_w1: torch.Tensor, w2: torch.Tensor, gated: bool = True) -> nn.Module:
    """A MoE module with device slots and the host copies EPLB stages."""
    module = nn.Module()
    module.w3_w1_weight = nn.Parameter(w3_w1.clone(), requires_grad=False)
    module.w2_weight = nn.Parameter(w2.clone(), requires_grad=False)
    module.rebuild_tensor_metadata = {}
    module.is_gated_activation = gated
    # Host copies are staged from the checkpoint in MajorK, like the slots.
    module.local_shared_w3_w1_tensors = w3_w1.clone()
    module.local_shared_w2_tensors = w2.clone()
    return module


class _NoAttributeAccess:
    """Fails if the helper reads the module before its empty-stack return."""

    def __getattr__(self, name):
        raise AssertionError(f"module.{name} accessed for an empty stack")


@pytest.mark.parametrize("empty", ["w3_w1", "w2", "both"])
def test_transform_returns_empty_stacks_unchanged(empty):
    w3_w1, w2 = _expert_stacks(HOST_NUM_EXPERTS)
    if empty in ("w3_w1", "both"):
        w3_w1 = w3_w1[:0]
    if empty in ("w2", "both"):
        w2 = w2[:0]

    out_w3_w1, out_w2 = BF16TRTLLMGenFusedMoEMethod()._transform_expert_stacks_for_trtllm_gen(
        _NoAttributeAccess(), w3_w1, w2
    )

    assert out_w3_w1 is w3_w1
    assert out_w2 is w2


def test_host_copies_match_transformed_slots():
    w3_w1, w2 = _expert_stacks(HOST_NUM_EXPERTS)
    module = _make_host_copy_module(w3_w1, w2)
    method = BF16TRTLLMGenFusedMoEMethod()

    method.process_weights_after_loading(module)
    method._prepare_shared_weights_for_finalization(module)

    host_w3_w1 = module.local_shared_w3_w1_tensors
    host_w2 = module.local_shared_w2_tensors
    # Per expert: [K / block_k, M, block_k].
    assert host_w3_w1.shape == (
        HOST_NUM_EXPERTS,
        HOST_HIDDEN_SIZE // BLOCK_K,
        2 * HOST_INTERMEDIATE_SIZE,
        BLOCK_K,
    )
    assert host_w2.shape == (
        HOST_NUM_EXPERTS,
        HOST_INTERMEDIATE_SIZE // BLOCK_K,
        HOST_HIDDEN_SIZE,
        BLOCK_K,
    )
    assert host_w3_w1.device == w3_w1.device
    assert host_w2.device == w2.device
    # A migration copies a host expert into a slot byte for byte, so the two
    # must hold the same layout.
    assert torch.equal(host_w3_w1, module.w3_w1_weight)
    assert torch.equal(host_w2, module.w2_weight)
    # And the layout did change from the staged MajorK copy.
    assert not torch.equal(host_w3_w1.flatten(), w3_w1.flatten())
    assert not torch.equal(host_w2.flatten(), w2.flatten())


def test_slots_and_host_copies_are_converted_once():
    w3_w1, w2 = _expert_stacks(HOST_NUM_EXPERTS)
    module = _make_host_copy_module(w3_w1, w2)
    method = BF16TRTLLMGenFusedMoEMethod()

    method.process_weights_after_loading(module)
    slots_w3_w1, slots_w2 = module.w3_w1_weight, module.w2_weight
    snapshot_w3_w1, snapshot_w2 = slots_w3_w1.detach().clone(), slots_w2.detach().clone()
    # The slots are BlockMajorK now, so a second call leaves them alone.
    method.process_weights_after_loading(module)
    assert module.w3_w1_weight is slots_w3_w1
    assert module.w2_weight is slots_w2
    assert torch.equal(module.w3_w1_weight, snapshot_w3_w1)
    assert torch.equal(module.w2_weight, snapshot_w2)

    method._prepare_shared_weights_for_finalization(module)
    host_w3_w1 = module.local_shared_w3_w1_tensors
    host_w2 = module.local_shared_w2_tensors
    assert torch.equal(host_w3_w1, slots_w3_w1)
    assert torch.equal(host_w2, slots_w2)
    # Host copies that are BlockMajorK already are kept as they are.
    method._prepare_shared_weights_for_finalization(module)
    assert module.local_shared_w3_w1_tensors is host_w3_w1
    assert module.local_shared_w2_tensors is host_w2


@pytest.mark.parametrize("empty_slot", ["w3_w1", "w2"])
def test_host_copies_unchanged_when_a_slot_stack_is_empty(empty_slot):
    w3_w1, w2 = _expert_stacks(HOST_NUM_EXPERTS)
    module = _make_host_copy_module(w3_w1, w2)
    empty_name = f"{empty_slot}_weight"
    setattr(
        module,
        empty_name,
        nn.Parameter(getattr(module, empty_name)[:0].clone(), requires_grad=False),
    )
    host_w3_w1 = module.local_shared_w3_w1_tensors
    host_w2 = module.local_shared_w2_tensors
    method = BF16TRTLLMGenFusedMoEMethod()

    # The device transform skips the empty layer, so its slots stay MajorK.
    method.process_weights_after_loading(module)
    method._prepare_shared_weights_for_finalization(module)

    assert module.local_shared_w3_w1_tensors is host_w3_w1
    assert module.local_shared_w2_tensors is host_w2
    assert torch.equal(host_w3_w1, w3_w1)
    assert torch.equal(host_w2, w2)


def _reference_kernel_layout(weight: torch.Tensor, permute_indices: torch.Tensor) -> torch.Tensor:
    """One expert ``[M, K]`` in shuffled BlockMajorK ``[K / block_k, M, block_k]``.

    Written out here rather than taken from BF16TRTLLMGenFusedMoEMethod, so a
    wrong row order or block split in the method shows up against it.
    """
    m, k = weight.shape
    return weight[permute_indices].reshape(m, k // BLOCK_K, BLOCK_K).permute(1, 0, 2).contiguous()


def _reference_w3_w1(expert: torch.Tensor, gated: bool) -> torch.Tensor:
    # A fresh cache: the method's cache is shared by its whole class, so an entry
    # that another layer or test left there must not decide the reference.
    permute_indices = trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        expert.view(torch.uint8), {}, epilogue_tile_m=EPILOGUE_TILE_M, is_gated_act_gemm=gated
    )
    return _reference_kernel_layout(expert, permute_indices)


def _reference_w2(expert: torch.Tensor) -> torch.Tensor:
    permute_indices = trtllmgen_maybe_get_cached_w2_permute_indices(
        expert.view(torch.uint8), {}, epilogue_tile_m=EPILOGUE_TILE_M
    )
    return _reference_kernel_layout(expert, permute_indices)


@pytest.mark.parametrize("gated", [True, False], ids=["gated", "non_gated"])
def test_slots_and_host_copies_match_a_per_expert_reference(gated: bool) -> None:
    """Slots and host copies hold every expert in the kernel layout of its activation.

    Equality between slots and host copies cannot show this on its own, because
    both go through the same conversion.
    """
    w3_w1, w2 = _expert_stacks(HOST_NUM_EXPERTS, gated=gated)
    module = _make_host_copy_module(w3_w1, w2, gated=gated)
    method = BF16TRTLLMGenFusedMoEMethod()

    method.process_weights_after_loading(module)
    method._prepare_shared_weights_for_finalization(module)

    for expert_id in range(HOST_NUM_EXPERTS):
        expected_w3_w1 = _reference_w3_w1(w3_w1[expert_id], gated)
        expected_w2 = _reference_w2(w2[expert_id])
        assert torch.equal(module.w3_w1_weight[expert_id], expected_w3_w1), expert_id
        assert torch.equal(module.local_shared_w3_w1_tensors[expert_id], expected_w3_w1), expert_id
        assert torch.equal(module.w2_weight[expert_id], expected_w2), expert_id
        assert torch.equal(module.local_shared_w2_tensors[expert_id], expected_w2), expert_id


def test_w3_w1_row_order_is_cached_per_gated_flag() -> None:
    """A gated and a non-gated layer with one w3/w1 shape each get their own row order.

    The permute cache is one dict for the whole class, so its key must carry the
    gated flag; without it the second layer would get the rows of the first.
    """
    method = BF16TRTLLMGenFusedMoEMethod()
    expert = torch.zeros(2 * HOST_INTERMEDIATE_SIZE, HOST_HIDDEN_SIZE, dtype=torch.bfloat16)

    gated = method._get_w3_w1_permute_indices(expert, is_gated_act_gemm=True)
    non_gated = method._get_w3_w1_permute_indices(expert, is_gated_act_gemm=False)

    for is_gated, got in ((True, gated), (False, non_gated)):
        expected = trtllmgen_maybe_get_cached_w3_w1_permute_indices(
            expert.view(torch.uint8),
            {},
            epilogue_tile_m=EPILOGUE_TILE_M,
            is_gated_act_gemm=is_gated,
        )
        assert torch.equal(got.cpu(), expected.cpu()), is_gated
    assert not torch.equal(gated.cpu(), non_gated.cpu())


# NVFP4 kernel scales


def test_split_backend_fc31_scale_c_uses_up_column():
    """fc31_scale_c rescales the gated intermediate, so it must come from the
    up half's alpha rather than the gate half's."""
    module = make_nvfp4_alpha_module(1)
    module.expert_size_per_partition = 1
    module.fc31_scale_c = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
    tmp = {0: nvfp4_expert_scales(0.25, 0.5, 0.5)}

    method = NVFP4TRTLLMGenFusedMoEBaseMethod()
    assert method.supports_split_gate_up_weight_scale_2
    module.fc31_up_alpha = torch.zeros(1)
    method._reconcile_and_compute_alphas(
        module,
        tmp,
        module.fc31_alpha.data,
        module.fc2_alpha.data,
        dst_fc31_up_alpha=module.fc31_up_alpha,
    )
    up_alpha = module.fc31_up_alpha.clone()

    method._compute_fc31_scale_c(module)

    torch.testing.assert_close(module.fc31_scale_c.data, module.fc2_input_scale.data * up_alpha)
    assert not torch.allclose(
        module.fc31_scale_c.data, module.fc2_input_scale.data * module.fc31_alpha.data
    )
    # The staging tensor is dropped once consumed.
    assert not hasattr(module, "fc31_up_alpha")


@pytest.mark.parametrize("group_size", [None, 16, 32, 128])
def test_w4a8_nvfp4_fp8_moe_allocates_kernel_fixed_scale_blocks(group_size: int | None) -> None:
    """W4A8 allocates 32-wide scales even for a default or 16-wide QuantConfig."""
    module = torch.nn.Module()
    module.quant_config = QuantConfig(quant_algo=QuantAlgo.W4A8_NVFP4_FP8, group_size=group_size)
    module.expert_size_per_partition = 2
    module.hidden_size = 128
    module.intermediate_size_per_partition = 64
    module.expand_intermediate_size_per_partition = 128
    module.bias = False
    method = W4A8NVFP4FP8TRTLLMGenFusedMoEMethod()
    # Exercise actual allocation; EPLB and runtime scale setup are independent.
    with (
        patch.object(method, "_online_eplb_not_verified"),
        patch.object(method, "setup_quant_scales"),
    ):
        method.create_weights(module)

    assert module.scaling_vector_size == 32
    assert module.w3_w1_weight_scale.shape == (2, 128, 4)
    assert module.w2_weight_scale.shape == (2, 128, 2)
    assert module.w3_w1_weight.shape == (2, 128, 64)
    assert module.w2_weight.shape == (2, 128, 32)


def _transform_inplace(
    fc1_weight: torch.Tensor,
    fc1_scale: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_scale: torch.Tensor,
    *,
    gated: bool,
) -> None:
    cache: dict[tuple, torch.Tensor] = {}
    nvfp4.transform_trtllm_gen_nvfp4_fc1_weight_inplace(fc1_weight, is_gated=gated, cache=cache)
    nvfp4.transform_trtllm_gen_nvfp4_fc1_scale_inplace(fc1_scale, is_gated=gated, cache=cache)
    nvfp4.transform_trtllm_gen_nvfp4_fc2_weight_inplace(fc2_weight, cache=cache)
    nvfp4.transform_trtllm_gen_nvfp4_fc2_scale_inplace(fc2_scale, cache=cache)


@pytest.mark.parametrize(("hidden", "padded_hidden"), [(512, 512), (2880, 3072)])
def test_streaming_pack_matches_independent_reference(hidden: int, padded_hidden: int) -> None:
    raw = raw_operands(hidden=hidden, padded_hidden=padded_hidden, gated=True)
    up, gate = raw.fc1_weight.chunk(2)
    up_scale, gate_scale = raw.fc1_scale.chunk(2)
    expected = reference_pack(raw, gated=True)
    shared = ExpertOperands(
        nvfp4.pack_trtllm_gen_nvfp4_fc1_weight(up, gate),
        nvfp4.pack_trtllm_gen_nvfp4_fc1_scale(up_scale, gate_scale),
        nvfp4.pack_trtllm_gen_nvfp4_fc2_weight(raw.fc2_weight),
        nvfp4.pack_trtllm_gen_nvfp4_fc2_scale(raw.fc2_scale),
    )
    torch.testing.assert_close(shared, expected, rtol=0, atol=0)


def test_reference_rejects_same_shape_fc1_weight_and_scale_mispacking() -> None:
    raw = raw_operands(hidden=512, padded_hidden=512, gated=True)
    correct = reference_pack(raw, gated=True)
    up, gate = raw.fc1_weight.chunk(2)
    swapped_halves = nvfp4.pack_trtllm_gen_nvfp4_fc1_weight(gate, up)
    unswizzled_scales = reference_fc1_rows(raw.fc1_scale, gated=True)

    assert swapped_halves.shape == correct.fc1_weight.shape
    assert unswizzled_scales.shape == correct.fc1_scale.shape
    with pytest.raises(AssertionError, match="Tensor-likes are not equal"):
        torch.testing.assert_close(swapped_halves, correct.fc1_weight, rtol=0, atol=0)
    with pytest.raises(AssertionError, match="Tensor-likes are not equal"):
        torch.testing.assert_close(unswizzled_scales, correct.fc1_scale, rtol=0, atol=0)


@pytest.mark.parametrize("hidden,padded_hidden,gated", PACKING_LAYOUTS)
def test_inplace_pack_matches_independent_reference(
    hidden: int, padded_hidden: int, gated: bool
) -> None:
    raw = raw_operands(hidden, padded_hidden, gated)
    expected = reference_pack(raw, gated)
    fc1_scale = raw.fc1_scale.view(torch.float8_e4m3fn)
    fc2_scale = raw.fc2_scale.view(torch.float8_e4m3fn)
    parameters = tuple(
        torch.nn.Parameter(tensor, requires_grad=False)
        for tensor in (raw.fc1_weight, fc1_scale, raw.fc2_weight, fc2_scale)
    )
    pointers = tuple(param.data_ptr() for param in parameters)

    fc1_weight, fc1_scale, fc2_weight, fc2_scale = parameters
    _transform_inplace(fc1_weight, fc1_scale, fc2_weight, fc2_scale, gated=gated)

    assert tuple(param.data_ptr() for param in parameters) == pointers
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)


def test_row_permutation_cache_separates_epilogue_tiles() -> None:
    cache: dict[tuple, torch.Tensor] = {}
    operand = torch.empty((128, 64), dtype=torch.uint8)
    fc1_64 = row_permutation.trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        operand, cache, epilogue_tile_m=64
    )
    fc1_128 = row_permutation.trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        operand, cache, epilogue_tile_m=128
    )
    fc1_128_ungated = row_permutation.trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        operand, cache, epilogue_tile_m=128, is_gated_act_gemm=False
    )
    fc1_sf_gated = row_permutation.trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        operand,
        cache,
        epilogue_tile_m=128,
        num_elts_per_sf=NVFP4_BLOCK_SIZE,
        is_gated_act_gemm=True,
    )
    fc1_sf_ungated = row_permutation.trtllmgen_maybe_get_cached_w3_w1_permute_indices(
        operand,
        cache,
        epilogue_tile_m=128,
        num_elts_per_sf=NVFP4_BLOCK_SIZE,
        is_gated_act_gemm=False,
    )
    fc2_64 = row_permutation.trtllmgen_maybe_get_cached_w2_permute_indices(
        operand, cache, epilogue_tile_m=64
    )
    fc2_128 = row_permutation.trtllmgen_maybe_get_cached_w2_permute_indices(
        operand, cache, epilogue_tile_m=128
    )
    row_ids = torch.arange(operand.shape[0], dtype=torch.long).unsqueeze(1)
    assert not torch.equal(fc1_64, fc1_128)
    assert not torch.equal(fc2_64, fc2_128)
    assert not torch.equal(fc1_128, fc1_128_ungated)
    assert not torch.equal(fc1_sf_gated, fc1_sf_ungated)
    assert torch.equal(fc1_128, reference_fc1_rows(row_ids, gated=True).squeeze(1))
    assert torch.equal(fc1_128_ungated, reference_fc1_rows(row_ids, gated=False).squeeze(1))
    assert torch.equal(fc1_sf_gated, reference_fc1_rows(row_ids, gated=True).squeeze(1))
    assert torch.equal(fc1_sf_ungated, reference_fc1_rows(row_ids, gated=False).squeeze(1))

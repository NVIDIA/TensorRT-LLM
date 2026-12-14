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
"""TRTLLM-Gen fused MoE weight layouts, refit and scale handling."""

from unittest.mock import patch

import pytest
import torch
from _torch.moe.moe_test_utils import begin_moe_refit, finalize_moe_refit
from _torch.moe.quantize_utils import make_nvfp4_alpha_module, nvfp4_expert_scales
from torch import nn
from transformers.configuration_utils import PretrainedConfig
from utils.util import getSMVersion

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod, SimpleActivation
from tensorrt_llm._torch.moe.fused_moe.create_moe import create_moe
from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    BF16TRTLLMGenFusedMoEMethod,
    NVFP4TRTLLMGenFusedMoEBaseMethod,
    W4A8NVFP4FP8TRTLLMGenFusedMoEMethod,
    trtllmgen_maybe_get_cached_w2_permute_indices,
    trtllmgen_maybe_get_cached_w3_w1_permute_indices,
)
from tensorrt_llm._torch.utils import ActivationType
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

# Non-gated BF16 layers update kernel-layout slots in place. Gated layers
# reload in creation layout and convert at finalize, preserving the storage
# captured by CUDA graphs.

NUM_EXPERTS = 16
TOP_K = 2
HIDDEN_SIZE = 1024
# TrtllmTrtllmGenBf16Impl.can_implement needs hidden_size and the per-rank
# intermediate size to be multiples of 128 (_SHAPE_ALIGNMENT); create_moe raises
# otherwise because backend degradation is off.
INTERMEDIATE_SIZE = 1024
# Bytes of one expert's projection ([I, H] or [H, I], bf16).
EXPERT_BYTES = INTERMEDIATE_SIZE * HIDDEN_SIZE * 2

requires_trtllm_gen_bf16_moe = pytest.mark.skipif(
    not torch.cuda.is_available() or getSMVersion() not in (100, 103),
    reason="TRTLLM-Gen BF16 MoE requires SM100 or SM103",
)

Weights = dict[str, torch.Tensor]


def _make_module(gated: bool) -> torch.nn.Module:
    pretrained_config = PretrainedConfig()
    pretrained_config.num_experts = NUM_EXPERTS
    pretrained_config.hidden_size = HIDDEN_SIZE
    pretrained_config.moe_intermediate_size = INTERMEDIATE_SIZE
    pretrained_config.intermediate_size = INTERMEDIATE_SIZE
    pretrained_config.torch_dtype = torch.bfloat16
    model_config = ModelConfig(pretrained_config=pretrained_config, moe_backend="TRTLLM")
    kwargs = {} if gated else {"activation": SimpleActivation(kind=ActivationType.Relu2)}
    module = create_moe(
        routing_method=RenormalizeMoeRoutingMethod(top_k=TOP_K),
        reduce_results=True,
        model_config=model_config,
        weight_loading_mode=MoEWeightLoadingMode.VANILLA,
        allow_backend_degradation=False,
        **kwargs,
    )
    module.cuda()
    # The premise of every test: create_moe wraps a TRTLLM-Gen BF16 leaf.
    assert isinstance(module.backend.quant_method, BF16TRTLLMGenFusedMoEMethod)
    return module


def _loaded_module(gated: bool, weights: Weights) -> torch.nn.Module:
    module = _make_module(gated)
    module.load_weights([dict(weights)])
    module.post_load_weights()
    return module


def _refit(
    module: torch.nn.Module, buckets: list[Weights], storage: tuple[int, int] | None = None
) -> None:
    """The engine's begin walk, one partial load per bucket, then its finalize walk.

    With ``storage``, also assert that the refit stays in place: the
    kernel-layout tensors are still registered after the begin walk and after
    finalize.
    """
    begin_moe_refit(module)
    if storage is not None:
        _assert_kept_in_kernel_layout(module, storage)
    for bucket in buckets:
        module.load_weights([dict(bucket)], allow_partial_loading=True)
    finalize_moe_refit(module)
    if storage is not None:
        _assert_kept_in_kernel_layout(module, storage)


def _expert_weights(gated: bool, seed: int) -> Weights:
    """VANILLA per-expert weights: w1/w3 [I, H], w2 [H, I]. A non-gated layer
    gets the empty w3 the Nemotron-H weight mapper passes."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, device="cuda").to(torch.bfloat16)

    weights: Weights = {}
    for e in range(NUM_EXPERTS):
        w1 = rand(INTERMEDIATE_SIZE, HIDDEN_SIZE)
        weights[f"{e}.w1.weight"] = w1
        weights[f"{e}.w3.weight"] = rand(INTERMEDIATE_SIZE, HIDDEN_SIZE) if gated else w1[:0]
        weights[f"{e}.w2.weight"] = rand(HIDDEN_SIZE, INTERMEDIATE_SIZE)
    return weights


def _pick(weights: Weights, experts: set[int], leaves: set[str]) -> Weights:
    return {
        k: v
        for k, v in weights.items()
        if int(k.split(".")[0]) in experts and k.split(".")[1] in leaves
    }


def _buckets(weights: Weights, order: str) -> list[Weights]:
    everyone = set(range(NUM_EXPERTS))
    low, high = set(range(NUM_EXPERTS // 2)), set(range(NUM_EXPERTS // 2, NUM_EXPERTS))
    return {
        "fc1_then_fc2": [_pick(weights, everyone, {"w1", "w3"}), _pick(weights, everyone, {"w2"})],
        "fc2_then_fc1": [_pick(weights, everyone, {"w2"}), _pick(weights, everyone, {"w1", "w3"})],
        "single_bucket": [weights],
        # fc1 and fc2 of one expert in different buckets, plus an empty bucket.
        "split_experts": [
            _pick(weights, high, {"w1", "w3"}),
            {},
            _pick(weights, low, {"w1", "w3"}) | _pick(weights, high, {"w2"}),
            _pick(weights, low, {"w2"}),
        ],
        # w1 and w3 of one expert in different buckets.
        "split_gate_up": [
            _pick(weights, everyone, {"w1"}),
            _pick(weights, everyone, {"w3"}),
            _pick(weights, everyone, {"w2"}),
        ],
    }[order]


def _snapshot(module: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    backend = module.backend
    return backend.w3_w1_weight.data.clone(), backend.w2_weight.data.clone()


def _storage(module: torch.nn.Module) -> tuple[int, int]:
    backend = module.backend
    return backend.w3_w1_weight.data_ptr(), backend.w2_weight.data_ptr()


def _fresh_load(gated: bool, weights: Weights) -> tuple[torch.Tensor, torch.Tensor]:
    module = _loaded_module(gated, weights)
    torch.cuda.synchronize()
    return _snapshot(module)


def _assert_matches(
    module: torch.nn.Module, expected: tuple[torch.Tensor, torch.Tensor], label: str
) -> None:
    for name, got, want in zip(("w3_w1_weight", "w2_weight"), _snapshot(module), expected):
        assert torch.equal(got, want), f"{label}: {name} after refit differs from a fresh load"


def _assert_kept_in_kernel_layout(module: torch.nn.Module, storage: tuple[int, int]) -> None:
    backend = module.backend
    assert backend.w3_w1_weight.dim() == 4 and backend.w2_weight.dim() == 4, (
        "a non-gated layer must keep its kernel-layout experts during a refit"
    )
    assert _storage(module) == storage, (
        "the kernel-layout storage must survive the refit (CUDA graphs captured it)"
    )


def _refit_peak(
    module: torch.nn.Module, buckets: list[Weights], storage: tuple[int, int] | None = None
) -> int:
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _refit(module, buckets, storage)
    return torch.cuda.max_memory_allocated() - base


@requires_trtllm_gen_bf16_moe
@pytest.mark.parametrize(
    "order", ["fc1_then_fc2", "fc2_then_fc1", "single_bucket", "split_experts", "split_gate_up"]
)
def test_inplace_refit_matches_fresh_load(order: str) -> None:
    initial, update = _expert_weights(False, seed=1), _expert_weights(False, seed=2)
    expected = _fresh_load(False, update)

    module = _loaded_module(False, initial)
    storage = _storage(module)
    begin_moe_refit(module)
    _assert_kept_in_kernel_layout(module, storage)
    for bucket in _buckets(update, order):
        module.load_weights([dict(bucket)], allow_partial_loading=True)
    finalize_moe_refit(module)
    _assert_matches(module, expected, order)
    _assert_kept_in_kernel_layout(module, storage)


@requires_trtllm_gen_bf16_moe
def test_repeated_inplace_refit_stays_in_place() -> None:
    """Every sync of an RL run takes the in-place path, not only the first."""
    module = _loaded_module(False, _expert_weights(False, seed=1))
    storage = _storage(module)
    for seed in (2, 3):
        update = _expert_weights(False, seed=seed)
        peak = _refit_peak(module, _buckets(update, "split_experts"), storage)
        # A few expert-sized temporaries, never a second copy of the layer.
        assert peak <= 4 * EXPERT_BYTES, f"refit seed {seed}: peak {peak} B"
        _assert_matches(module, _fresh_load(False, update), f"refit seed {seed}")


@requires_trtllm_gen_bf16_moe
@pytest.mark.parametrize("delivered", ["half_the_experts", "w2_only"])
def test_undelivered_experts_keep_their_weights(delivered: str) -> None:
    initial, update = _expert_weights(False, seed=1), _expert_weights(False, seed=2)
    everyone, low = set(range(NUM_EXPERTS)), set(range(NUM_EXPERTS // 2))
    if delivered == "half_the_experts":
        bucket = _pick(update, low, {"w1", "w3", "w2"})
        mixed = {k: (update if int(k.split(".")[0]) in low else initial)[k] for k in initial}
    else:
        bucket = _pick(update, everyone, {"w2"})
        mixed = {k: (update if k.split(".")[1] == "w2" else initial)[k] for k in initial}

    module = _loaded_module(False, initial)
    _refit(module, [bucket], _storage(module))
    _assert_matches(module, _fresh_load(False, mixed), delivered)


@requires_trtllm_gen_bf16_moe
def test_untouched_layer_keeps_its_weights() -> None:
    """A layer no bucket touches: only the pre_reload and finalize walks run."""
    initial = _expert_weights(False, seed=1)
    module = _loaded_module(False, initial)
    _refit(module, [], _storage(module))
    _assert_matches(module, _fresh_load(False, initial), "untouched")


@requires_trtllm_gen_bf16_moe
@pytest.mark.parametrize("gated", [False, True], ids=["relu2", "swiglu"])
def test_repeated_finalize_is_a_no_op(gated: bool) -> None:
    """A layer already in the kernel layout is not converted again."""
    module = _loaded_module(gated, _expert_weights(gated, seed=1))
    storage, before = _storage(module), _snapshot(module)
    finalize_moe_refit(module)
    _assert_kept_in_kernel_layout(module, storage)
    _assert_matches(module, before, "second finalize")


@requires_trtllm_gen_bf16_moe
def test_reload_before_the_first_finalize_loads_in_the_creation_layout() -> None:
    """A layer not converted yet has nothing to update in place: the reload
    writes its creation-layout tensors and finalize converts them."""
    update = _expert_weights(False, seed=2)
    module = _make_module(False)
    begin_moe_refit(module)
    assert module.backend.w3_w1_weight.dim() == 3, "nothing to keep before the first finalize"
    module.load_weights([dict(update)])
    finalize_moe_refit(module)
    _assert_matches(module, _fresh_load(False, update), "reload before the first finalize")


@requires_trtllm_gen_bf16_moe
@pytest.mark.parametrize("projection", ["w3_w1", "w2"])
def test_missing_expert_fails_a_non_partial_load(projection: str) -> None:
    module = _loaded_module(False, _expert_weights(False, seed=1))
    begin_moe_refit(module)
    leaves = {"w1", "w3"} if projection == "w3_w1" else {"w2"}
    update = _expert_weights(False, seed=2)
    bucket = {
        k: v
        for k, v in update.items()
        if not (k.split(".")[0] == "0" and k.split(".")[1] in leaves)
    }
    with pytest.raises(ValueError, match="allow_partial_loading is not set"):
        module.load_weights([bucket])


@requires_trtllm_gen_bf16_moe
@pytest.mark.parametrize("order", ["split_experts", "split_gate_up"])
def test_gated_layer_takes_the_re_creating_path(order: str) -> None:
    """w3 and w1 rows of one expert are interleaved, and a bucket may carry only
    one of them, so a gated layer re-creates and converts at finalize."""
    initial, update = _expert_weights(True, seed=1), _expert_weights(True, seed=2)
    module = _loaded_module(True, initial)
    storage = _storage(module)
    begin_moe_refit(module)
    assert module.backend.w3_w1_weight.dim() == 3, "a gated layer must take the re-creating path"
    for bucket in _buckets(update, order):
        module.load_weights([dict(bucket)], allow_partial_loading=True)
    finalize_moe_refit(module)
    _assert_matches(module, _fresh_load(True, update), f"gated {order}")
    assert module.backend.w3_w1_weight.dim() == 4 and _storage(module) == storage, (
        "the re-creating path must copy back into the storage CUDA graphs captured"
    )


@requires_trtllm_gen_bf16_moe
def test_gated_layer_in_kernel_layout_refuses_a_split_gate_up_load() -> None:
    """Without pre_reload_weights a gated layer stays in the kernel layout, where
    one half of an expert cannot be written alone."""
    module = _loaded_module(True, _expert_weights(True, seed=1))
    w1_only = _buckets(_expert_weights(True, seed=2), "split_gate_up")[0]
    with pytest.raises(ValueError, match="needs w1 and w3 of an expert in one load"):
        module.load_weights([dict(w1_only)], allow_partial_loading=True)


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


@pytest.mark.cpu_only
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


@pytest.mark.cpu_only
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


@pytest.mark.cpu_only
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


@pytest.mark.cpu_only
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


@pytest.mark.cpu_only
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


@pytest.mark.cpu_only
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


@pytest.mark.cpu_only
def test_split_backend_fc31_scale_c_uses_up_column():
    """fc31_scale_c rescales the gated intermediate, so it must come from the
    up half's alpha rather than the gate half's."""
    module = make_nvfp4_alpha_module(1)
    module.expert_size_per_partition = 1
    module.fc31_scale_c = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
    tmp = {0: nvfp4_expert_scales(0.25, 0.5, 0.5)}

    method = NVFP4TRTLLMGenFusedMoEBaseMethod.__new__(NVFP4TRTLLMGenFusedMoEBaseMethod)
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


@pytest.mark.cpu_only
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

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Integration tests for the routed-expert MoE LoRA *CUDA-graph slot-table*
Python wiring.

The op-level tests (`test_moe_lora_op.py`, `test_moe_lora_grouped_gemm.py`)
exercise `torch.ops.trtllm.fused_moe` with hand-built slot kwargs, bypassing the
plumbing that actually produces those kwargs at decode time. These tests cover
that glue end-to-end on the Python side, without model weights or the built C++
op:

  * `CudaGraphLoraParams.get_moe_slot_inputs` packs the per-module
    (A, B, dora) slot-pointer table and the matching per-slot rank table, masked
    to the slots that actually carry weights for that layer and module.
  * `CutlassMoELoraMixin._extract_moe_lora_tensors_cuda_graph` threads those tables
    plus `token_to_slot` into the slot-indexed kwargs the op consumes, applying
    the moe_h_to_4h->fc1 / moe_gate->gated / moe_4h_to_h->fc2 mapping and the
    global `max_rank`.

`CudaGraphLoraParams` allocates pinned host buffers and moves a small tensor to
CUDA at construction, so tests exercising it require a GPU, but no weights and
no `trtllm::fused_moe` op. The workspace-reservation test patches it out and
intentionally runs on CPU.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe.cutlass import CutlassMoELoraMixin
from tensorrt_llm._torch.peft.lora.adapter_slot_manager import AdapterSlotManager
from tensorrt_llm._torch.peft.lora.cuda_graph_lora_manager import CudaGraphLoraManager
from tensorrt_llm._torch.peft.lora.cuda_graph_lora_params import CudaGraphLoraParams
from tensorrt_llm._torch.peft.lora.layer import LoraModuleType
from tensorrt_llm._torch.peft.lora.manager import LoraModelConfig

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CudaGraphLoraParams allocates pinned/CUDA buffers; requires a GPU.",
)

_HIDDEN = 128
_INTER = 256


@pytest.mark.parametrize(
    ("max_batch_size", "max_tokens_per_seq", "max_num_tokens", "expected_tokens"),
    ((4, 1, 256, 256), (4, 8, 16, 32)),
)
def test_workspace_reservation_uses_largest_token_capacity(
    max_batch_size: int, max_tokens_per_seq: int, max_num_tokens: int, expected_tokens: int
) -> None:
    reservations: list[tuple[int, int, int]] = []

    class _MoeStub(torch.nn.Module):
        def reserve_moe_lora_cuda_graph_workspace(
            self, max_num_tokens: int, max_lora_rank: int, max_lora_size: int
        ) -> None:
            reservations.append((max_num_tokens, max_lora_rank, max_lora_size))

    model = torch.nn.Module()
    model.moe = _MoeStub()
    lora_model_config = LoraModelConfig(
        lora_target_modules=[],
        trtllm_modules_to_hf_modules={},
        hidden_size=_HIDDEN,
        dtype="bfloat16",
    )
    with patch("tensorrt_llm._torch.peft.lora.cuda_graph_lora_manager.CudaGraphLoraParams"):
        CudaGraphLoraManager(
            max_lora_size=1,
            max_batch_size=max_batch_size,
            max_lora_rank=16,
            model=model,
            lora_model_config=lora_model_config,
            device="cpu",
            max_tokens_per_seq=max_tokens_per_seq,
            max_num_tokens=max_num_tokens,
        )

    assert reservations == [(expected_tokens, 16, 1)]


class _ExtractStub:
    """Minimal stand-in for a CUTLASS LoRA leaf so the unbound extraction method
    can run without constructing a full MoE layer. The method reads
    `self.layer_idx` and the shared slot-gathering and fc1/fc2 checking helpers,
    borrowed from `CutlassMoELoraMixin`."""

    _gather_moe_lora_slots = CutlassMoELoraMixin._gather_moe_lora_slots
    _empty_kernel_slot_dict = staticmethod(CutlassMoELoraMixin._empty_kernel_slot_dict)
    _require_fc1_fc2 = staticmethod(CutlassMoELoraMixin._require_fc1_fc2)

    def __init__(self, layer_idx):
        self.layer_idx = layer_idx


_MODULE_IDS = (
    int(LoraModuleType.MOE_H_TO_4H),
    int(LoraModuleType.MOE_GATE),
    int(LoraModuleType.MOE_4H_TO_H),
)


def _make_params(
    max_lora_size: int = 2,
    max_rank: int = 8,
    max_batch_size: int = 2,
    layer_idxs: tuple[int, ...] = (0,),
) -> tuple[
    CudaGraphLoraParams,
    CudaGraphLoraParams.LoraLayerKey,
    tuple[int, int, int],
]:
    """Build a CudaGraphLoraParams carrying one MoE layer per entry in
    `layer_idxs`, each with all three routed-expert modules
    (fc1=moe_h_to_4h, gated=moe_gate, fc2=moe_4h_to_h)."""
    keys = [
        CudaGraphLoraParams.LoraLayerKey(layer_idx=layer_idx, module_ids=_MODULE_IDS)
        for layer_idx in layer_idxs
    ]
    layer_info = {
        key: CudaGraphLoraParams.LoraLayerInfo(
            module_num=3,
            # fc1/gated produce intermediate_size, fc2 produces hidden_size.
            output_sizes=[_INTER, _INTER, _HIDDEN],
        )
        for key in keys
    }
    params = CudaGraphLoraParams(
        max_batch_size=max_batch_size,
        max_lora_size=max_lora_size,
        max_rank=max_rank,
        layer_info=layer_info,
    )
    return params, keys[0], _MODULE_IDS


def _fake_ptr(module_id, slot, side):
    """Distinct non-zero int64 pointer bits per (module, slot, A/B side)."""
    return (int(module_id) << 40) | (int(slot) << 8) | int(side)


def _populate_pointers(params, key, module_ids, rank):
    """Fill per-module A/B host pointer tables and the shared per-slot rank
    table, mimicking what the PEFT cache manager would do for occupied slots."""
    layer_param = params.layer_params[key]
    for local_id, module_id in enumerate(module_ids):
        for slot in range(params.max_lora_size):
            layer_param.h_b_ptrs[local_id, slot] = _fake_ptr(module_id, slot, 0)
            layer_param.h_b_prime_ptrs[local_id, slot] = _fake_ptr(module_id, slot, 1)
    for slot in range(params.max_lora_size):
        params.slot_ranks_host[slot] = rank


@requires_cuda
def test_get_moe_slot_inputs_packs_pointers_and_ranks():
    rank = 8
    params, key, module_ids = _make_params(max_lora_size=2, max_rank=rank)
    _populate_pointers(params, key, module_ids, rank)

    for module_id in module_ids:
        out = params.get_moe_slot_inputs(layer_idx=0, module_id=module_id)
        assert out is not None
        ranks_host, packed = out
        assert ranks_host.shape == (params.max_lora_size,)
        assert packed.shape == (params.max_lora_size, 3)
        for slot in range(params.max_lora_size):
            # Every slot here has real pointers, so the global rank survives
            # masking.
            assert ranks_host[slot].item() == rank
            assert packed[slot, 0].item() == _fake_ptr(module_id, slot, 0)  # A
            assert packed[slot, 1].item() == _fake_ptr(module_id, slot, 1)  # B
            assert packed[slot, 2].item() == 0  # dora always zero

    # Unknown (layer, module) returns None rather than raising.
    assert (
        params.get_moe_slot_inputs(layer_idx=0, module_id=int(LoraModuleType.ATTENTION_QKV)) is None
    )
    assert (
        params.get_moe_slot_inputs(layer_idx=99, module_id=int(LoraModuleType.MOE_H_TO_4H)) is None
    )


@requires_cuda
def test_slot_ranks_are_masked_where_the_layer_has_no_adapter_weights():
    """A slot's rank must read 0 on any layer/module the adapter does not target.

    `slot_ranks_host` is global to the adapter, but the pointer tables are per
    layer and module. The grouped-GEMM problem builder treats rank > 0 as an
    active adapter and dereferences the A/B pointers, so an unmasked rank on an
    uncovered layer builds a rank-sized GEMM off a null pointer (illegal memory
    access).
    """
    rank = 8
    bare_layer, covered_layer = 0, 1
    params, _, module_ids = _make_params(
        max_lora_size=1, max_rank=rank, max_batch_size=1, layer_idxs=(bare_layer, covered_layer)
    )

    # Occupied slot whose adapter only carries weights for `covered_layer`,
    # exactly what a single-layer routed-expert adapter produces.
    covered_key = CudaGraphLoraParams.LoraLayerKey(layer_idx=covered_layer, module_ids=module_ids)
    covered_param = params.layer_params[covered_key]
    for local_id, module_id in enumerate(module_ids):
        covered_param.h_b_ptrs[local_id, 0] = _fake_ptr(module_id, 0, 0)
        covered_param.h_b_prime_ptrs[local_id, 0] = _fake_ptr(module_id, 0, 1)
    params.slot_ranks_host[0] = rank

    for module_id in module_ids:
        covered_ranks, covered_ptrs = params.get_moe_slot_inputs(covered_layer, module_id)
        assert covered_ranks[0].item() == rank
        assert covered_ptrs[0, 0].item() != 0 and covered_ptrs[0, 1].item() != 0

        bare_ranks, bare_ptrs = params.get_moe_slot_inputs(bare_layer, module_id)
        assert bare_ptrs[0, 0].item() == 0 and bare_ptrs[0, 1].item() == 0
        assert bare_ranks[0].item() == 0, (
            f"layer {bare_layer} module {module_id} has no adapter weights but "
            f"advertises rank {bare_ranks[0].item()}; the grouped GEMM would "
            "dereference a null pointer."
        )
    # The global table itself is untouched: masking is per layer/module only.
    assert params.slot_ranks_host[0].item() == rank


@requires_cuda
def test_update_weight_pointers_masks_ranks_for_uncovered_layers():
    """`update_weight_pointers` refreshes cached tables in place for replay, so
    the rank masking must be reapplied there too -- not only on the first
    `get_moe_slot_inputs` call."""
    rank = 4
    bare_layer, covered_layer = 0, 1
    params, _, module_ids = _make_params(
        max_lora_size=1, max_rank=rank, max_batch_size=1, layer_idxs=(bare_layer, covered_layer)
    )

    # Hold the tables from *before* the update and assert on those objects. A
    # captured graph replays against these exact buffers by address and never
    # re-enters Python, so reading them back through get_moe_slot_inputs
    # afterwards would test the getter instead: if that call refreshed, this test
    # would pass even with the refresh removed from update_weight_pointers, while
    # replay used stale tables.
    cached = {
        (layer_idx, module_id): params.get_moe_slot_inputs(layer_idx, module_id)
        for layer_idx in (bare_layer, covered_layer)
        for module_id in module_ids
    }

    task_id = 7
    peft_configs = [
        SimpleNamespace(
            layer_id=covered_layer,
            module_id=module_id,
            adapter_size=rank,
            weights_in_pointer=_fake_ptr(module_id, 0, 0),
            weights_out_pointer=_fake_ptr(module_id, 0, 1),
        )
        for module_id in module_ids
    ]
    params.update_weight_pointers({task_id: peft_configs}, (task_id,))

    for module_id in module_ids:
        assert cached[(covered_layer, module_id)][0][0].item() == rank
        assert cached[(bare_layer, module_id)][0][0].item() == 0


@requires_cuda
def test_get_moe_slot_inputs_packed_buffer_is_address_stable():
    """The packed (A, B, dora) buffer must be cached per (layer, module) so its
    data_ptr() is stable across calls *and* across an update, which is what
    CUDA-graph capture records."""
    rank = 4
    params, key, module_ids = _make_params(max_lora_size=2, max_rank=rank)
    _populate_pointers(params, key, module_ids, rank)

    mid = int(LoraModuleType.MOE_H_TO_4H)
    ranks_first, packed_first = params.get_moe_slot_inputs(layer_idx=0, module_id=mid)
    first_ptr = packed_first.data_ptr()
    first_ranks_ptr = ranks_first.data_ptr()

    # Re-point slot 0 through update_weight_pointers, the only thing that writes
    # the host pointer tables in production. Poking layer_params directly and
    # re-reading would instead assert that the getter refreshes -- which it
    # deliberately no longer does, so that a missing refresh in the writer cannot
    # hide behind a read.
    task_id = 3
    moved = _fake_ptr(mid, 0, 0) + 777
    params.update_weight_pointers(
        {
            task_id: [
                SimpleNamespace(
                    layer_id=0,
                    module_id=module_id,
                    adapter_size=rank,
                    weights_in_pointer=(moved if module_id == mid else _fake_ptr(module_id, 0, 0)),
                    weights_out_pointer=_fake_ptr(module_id, 0, 1),
                )
                for module_id in module_ids
            ]
        },
        (task_id, None),
    )

    ranks_second, packed_second = params.get_moe_slot_inputs(layer_idx=0, module_id=mid)
    # Same backing buffers -- a captured graph replays against these addresses.
    assert packed_second.data_ptr() == first_ptr
    # The masked rank table is likewise cached, since the captured H2D copy reads
    # it by address at replay.
    assert ranks_second.data_ptr() == first_ranks_ptr
    # ...and the update reached them in place.
    assert packed_second[0, 0].item() == moved
    assert ranks_second[0].item() == rank


@requires_cuda
def test_extract_moe_lora_tensors_cuda_graph_wires_slot_tables():
    """End-to-end Python wiring: get_moe_slot_inputs -> the slot-indexed kwargs
    that torch.ops.trtllm.fused_moe consumes."""
    rank = 8
    num_seqs = 2
    params, key, module_ids = _make_params(max_lora_size=2, max_rank=rank, max_batch_size=num_seqs)
    _populate_pointers(params, key, module_ids, rank)
    # token 0 -> slot 1, token 1 -> slot 0.
    params.update_sorted_indices([1, 0])

    lora_params = {
        "use_cuda_graph_mode": True,
        "cuda_graph_params": params,
        "num_seqs": num_seqs,
        "data_type": torch.float8_e4m3fn,
    }
    kwargs = CutlassMoELoraMixin._extract_moe_lora_tensors_cuda_graph(_ExtractStub(0), lora_params)
    assert kwargs is not None

    # max_rank is the global cap, not a per-step value.
    assert kwargs["lora_max_low_rank"] == rank
    assert kwargs["lora_dtype"] == torch.float8_e4m3fn

    # All three modules present, mapped to their kernel slots.
    for kernel, module_id in (
        ("fc1", int(LoraModuleType.MOE_H_TO_4H)),
        ("gated", int(LoraModuleType.MOE_GATE)),
        ("fc2", int(LoraModuleType.MOE_4H_TO_H)),
    ):
        ranks = kwargs[f"{kernel}_slot_lora_ranks"]
        ptrs = kwargs[f"{kernel}_slot_lora_weight_ptrs"]
        assert ranks.shape == (params.max_lora_size,)
        assert ptrs.shape == (params.max_lora_size, 3)
        for slot in range(params.max_lora_size):
            assert ranks[slot].item() == rank
            assert ptrs[slot, 0].item() == _fake_ptr(module_id, slot, 0)
            assert ptrs[slot, 1].item() == _fake_ptr(module_id, slot, 1)

    # token_to_slot is sliced to the live token count and matches the routing.
    token_to_slot = kwargs["token_to_slot"]
    assert token_to_slot.shape == (num_seqs,)
    assert token_to_slot[0].item() == 1
    assert token_to_slot[1].item() == 0


@requires_cuda
def test_extract_returns_none_without_moe_lora_for_the_layer():
    params, _, _ = _make_params(max_rank=8)

    # layer_idx None -> no MoE LoRA for this layer.
    none_layer = CutlassMoELoraMixin._extract_moe_lora_tensors_cuda_graph(
        _ExtractStub(None), {"cuda_graph_params": params, "num_seqs": 1}
    )
    assert none_layer is None

    # No cuda_graph_params -> None.
    assert (
        CutlassMoELoraMixin._extract_moe_lora_tensors_cuda_graph(_ExtractStub(0), {"num_seqs": 1})
        is None
    )

    # A layer the graph layer map does not carry -> None.
    assert (
        CutlassMoELoraMixin._extract_moe_lora_tensors_cuda_graph(
            _ExtractStub(1), {"cuda_graph_params": params, "num_seqs": 1}
        )
        is None
    )


@requires_cuda
def test_extract_rejects_a_layer_with_only_one_of_fc1_fc2():
    """The kernel reads both the fc1 and fc2 tables, so a layer carrying only
    one is an error, as on the per-request path, rather than a LoRA delta
    silently dropped."""
    fc1_only_key = CudaGraphLoraParams.LoraLayerKey(
        layer_idx=0, module_ids=(int(LoraModuleType.MOE_H_TO_4H),)
    )
    fc1_only = CudaGraphLoraParams(
        max_batch_size=1,
        max_lora_size=1,
        max_rank=8,
        layer_info={
            fc1_only_key: CudaGraphLoraParams.LoraLayerInfo(module_num=1, output_sizes=[_INTER])
        },
    )
    with pytest.raises(ValueError, match="moe_4h_to_h"):
        CutlassMoELoraMixin._extract_moe_lora_tensors_cuda_graph(
            _ExtractStub(0), {"cuda_graph_params": fc1_only, "num_seqs": 1}
        )


@requires_cuda
def test_pointers_follow_an_adapter_that_was_reloaded_into_its_slot():
    """An adapter that the device cache evicted and loaded again keeps its slot but not its address."""
    params, _, module_ids = _make_params(max_lora_size=2, max_rank=16, max_batch_size=4)
    manager = CudaGraphLoraManager.__new__(CudaGraphLoraManager)
    manager.adapter_slot_manager = AdapterSlotManager(2)
    manager._slot_configs = {}
    manager.cuda_graph_lora_params = params
    manager.lora_aux_stream = None
    requests = SimpleNamespace(
        num_context_requests=0, generation_requests=[SimpleNamespace(lora_task_id=7)]
    )
    metadata = SimpleNamespace(host_request_types=None, prompt_lens_cpu=None, num_seqs=1)

    def prepare(address: int) -> set[int]:
        # New config objects in each step, as from the bindings of the cache manager.
        table = {
            7: [
                SimpleNamespace(
                    layer_id=0,
                    module_id=module_id,
                    adapter_size=16,
                    weights_in_pointer=address,
                    weights_out_pointer=address,
                )
                for module_id in module_ids
            ]
        }
        cache = SimpleNamespace(
            get_and_reset_batch_peft_table=lambda: table,
            is_task_cached_device=lambda task_id: True,
            data_type=torch.bfloat16,
        )
        manager.prepare_cuda_graph_lora_params(requests, metadata, cache)
        return {p for layer in params.layer_params.values() for p in layer.h_b_ptrs[:, 0].tolist()}

    with patch.object(
        params, "update_weight_pointers", wraps=params.update_weight_pointers
    ) as update:
        assert prepare(0x1000) == {0x1000}
        assert prepare(0x1000) == {0x1000}
        assert update.call_count == 1  # no update while the addresses stay the same
        assert prepare(0x2000) == {0x2000}

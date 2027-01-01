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
"""MegaMoE uGPU weight layout, installation, rollback and release.

These CPU tests do not verify physical memory locality or GPU numerics.
"""

import gc
import weakref
from unittest.mock import Mock

import pytest
import torch
from _torch.moe.impls.trtllm_cutedsl_mega_moe.test_megamoe_ugpu_helpers import (
    MockVmm,
    _backend,
    _localized,
    _packed,
    env,
    packed_weights,
)

from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl, ugpu_weights
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as backend_module

__all__ = ["env"]

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("layout", ["none", "expert_half", "n_split"])
def test_combine_format(env, monkeypatch, layout):
    monkeypatch.setenv("MEGAMOE_UGPU_LAYOUT", layout)
    assert _backend().combine_format == "bf16"
    target = _backend(use_low_precision_moe_combine=True)
    assert target.combine_format == ("16e2m1xbf16" if layout == "none" else "bf16")
    if layout != "none":
        target.ep_size = 2
        target._configure_ugpu_localization(layout)
    for fmt in ("bf16", "16e2m1xbf16", "32e4m3xe8m0"):
        monkeypatch.setenv("MEGAMOE_COMBINE_FORMAT", fmt)
        assert _backend().combine_format == fmt
        assert _backend(use_low_precision_moe_combine=True).combine_format == fmt
        draft = _backend(is_speculative_draft=True, use_low_precision_moe_combine=True)
        assert draft.combine_format == "bf16"


def test_default_off_and_invalid_layout_rejected(env, monkeypatch) -> None:
    backend = _backend()
    assert backend._ugpu_weight_layout == "none" and backend._ugpu_weight_owner is None
    monkeypatch.setenv("MEGAMOE_UGPU_LAYOUT", "bogus")
    with pytest.raises(ValueError, match="expert_half or n_split"):
        backend.create_weights()
    assert backend._ugpu_weight_layout == "none" and not env.placements


def test_post_load_installs_once_and_releases_original_bank(env) -> None:
    backend = _localized(env)
    originals = _packed(backend)
    expected = {name: tensor.detach().clone() for name, tensor in originals.items()}
    vectors = [backend.fc31_alpha, backend.fc2_alpha, backend.fc1_norm_const]
    released = [weakref.ref(tensor) for tensor in originals.values()]
    del originals
    backend.post_load_weights()
    backend.transform_weights()
    assert env.placements == ["n_split"]
    # The SM dies are mapped before the weights move, ahead of any graph capture.
    assert env.die_mask_calls == 1
    for name, original in expected.items():
        placed = getattr(backend, name)
        halves = placed.view(2, 2, original.shape[1] // 2, *original.shape[2:])
        torch.testing.assert_close(torch.cat((halves[0], halves[1]), dim=1), original)
    assert [backend.fc31_alpha, backend.fc2_alpha, backend.fc1_norm_const] == vectors
    gc.collect()
    assert all(ref() is None for ref in released)
    # The bank fits, so the cached banks of earlier layers stay with PyTorch.
    env.empty_cache.assert_not_called()
    assert backend.release_ugpu_localized_weights() == sum(t.numel() for t in expected.values())
    assert backend._ugpu_weight_owner is None
    assert all(getattr(backend, name).numel() == 0 for name in backend._UGPU_PACKED_PARAMS)
    env.driver.assert_empty()
    assert backend.release_ugpu_localized_weights() == 0


def test_install_returns_cached_banks_and_retries_when_a_die_runs_out(env) -> None:
    backend = _localized(env)
    _packed(backend)
    env.driver.fail_operation = "create"
    env.driver.fail_error = ugpu_weights.LocalizedAllocationOutOfMemory
    backend._install_ugpu_localized_weights()
    env.empty_cache.assert_called_once()
    assert env.placements == ["n_split", "n_split"]
    assert backend._ugpu_weight_owner is not None
    backend.release_ugpu_localized_weights()
    env.driver.assert_empty()


def test_install_failing_again_after_the_retry_keeps_the_original_bank(env, monkeypatch) -> None:
    backend = _localized(env)
    originals = _packed(backend)

    def out_of_memory(*tensors, mode):
        env.placements.append(mode)
        raise ugpu_weights.LocalizedAllocationOutOfMemory("injected")

    monkeypatch.setattr(backend_module, "localize_megamoe_weights", out_of_memory)
    with pytest.raises(ugpu_weights.LocalizedAllocationOutOfMemory):
        backend._install_ugpu_localized_weights()
    env.empty_cache.assert_called_once()
    assert env.placements == ["n_split", "n_split"]
    assert backend._ugpu_weight_owner is None
    assert all(getattr(backend, name) is tensor for name, tensor in originals.items())


def test_subclass_with_its_own_dispatch_is_rejected(env) -> None:
    class OwnDispatch(MegaMoECuteDsl):
        _supports_ugpu_localization = False

    backend = _backend(OwnDispatch)
    backend.ep_size = 2
    with pytest.raises(
        ValueError, match="MEGAMOE_UGPU_LAYOUT=n_split is not supported by OwnDispatch"
    ):
        backend._configure_ugpu_localization("n_split")
    assert backend._ugpu_weight_layout == "none" and not env.placements


def test_failed_commit_restores_original_bank(env, monkeypatch) -> None:
    backend = _localized(env)
    originals = _packed(backend)
    real_setattr = type(backend).__setattr__

    def fail_second_swap(self, name, value):
        if name == "mega_fc1_weight_sf" and value is not originals[name]:
            raise RuntimeError("commit failed")
        real_setattr(self, name, value)

    monkeypatch.setattr(type(backend), "__setattr__", fail_second_swap)
    with pytest.raises(RuntimeError, match="commit failed"):
        backend._install_ugpu_localized_weights()
    assert all(getattr(backend, name) is value for name, value in originals.items())
    assert backend._ugpu_weight_owner is None
    env.driver.assert_empty()


@pytest.mark.parametrize(
    "field,value,ep_size",
    [("combine_format", "32e4m3xe8m0", 2), ("layer_load_balancer", object(), 2), (None, None, 1)],
)
def test_unsupported_configuration_fails_closed(env, field, value, ep_size) -> None:
    backend = _backend()
    backend.ep_size = ep_size
    if field is not None:
        setattr(backend, field, value)
    with pytest.raises(ValueError):
        backend._configure_ugpu_localization("n_split")
    assert backend._ugpu_weight_layout == "none" and not env.placements


@pytest.mark.parametrize(
    "layout,buckets,shape,limit",
    [
        ("expert_half", [64, 1024, 4096], None, 1024),
        ("expert_half", [64, 1024], None, None),
        ("n_split", [64, 1024, 4096], None, None),
        # DeepSeek-V4.1-Flash's generation-phase buckets reach 4096 rows per rank.
        ("expert_half", [64, 1024, 4096], (5120, 2304, 6), None),
        ("expert_half", [64, 1024, 4096, 8192], (5120, 2304, 6), 4096),
    ],
)
def test_expert_half_warns_when_it_also_serves_larger_steps(
    env, monkeypatch, layout, buckets, shape, limit
) -> None:
    warn = Mock()
    monkeypatch.setattr(backend_module.logger, "warning_once", warn)
    backend = _backend()
    if shape is not None:
        backend.hidden_size, backend.intermediate_size_per_partition = shape[:2]
        backend.routing_method.top_k = shape[2]
    backend.ep_size = 2
    backend._maxt_buckets = buckets
    backend._configure_ugpu_localization(layout)
    assert warn.called == (limit is not None)
    if limit is not None:
        assert f"at most {limit} tokens per rank" in warn.call_args.args[0]


# Weight placement and lifetime


@pytest.mark.parametrize("shape", [(3, 512, 64), (5, 65536), (4, 1024, 512), (12, 40960)])
@pytest.mark.parametrize("granularity", [4096, 2 * 1024 * 1024])
def test_die_major_halves_have_exact_mapping_boundary_and_roundtrip_bytes(shape, granularity):
    source = torch.randint(
        0, 256, shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(6)
    )
    plan = ugpu_weights.plan_packed_weight_layout(shape, mode="n_split", granularity=granularity)
    destination = torch.empty(plan.target_shape, dtype=torch.uint8)
    ugpu_weights.reorder_packed_weight(source, destination, plan)
    experts, rows = shape[:2]
    lower, upper = destination[:experts], destination[experts:]
    torch.testing.assert_close(lower, source[:, : rows // 2], rtol=0, atol=0)
    torch.testing.assert_close(upper, source[:, rows // 2 :], rtol=0, atol=0)
    torch.testing.assert_close(torch.cat((lower, upper), dim=1), source, rtol=0, atol=0)
    assert plan.tensor_offset + plan.payload_bytes // 2 == plan.die1_offset
    assert plan.die1_offset % granularity == 0
    assert plan.tensor_offset % 128 == 0
    assert plan.boundary_spill_bytes == 0
    assert plan.reserved_bytes - plan.payload_bytes < 2 * granularity
    if source.ndim == 3:
        transposed = destination.transpose(1, 2)
        assert transposed.stride() == (shape[1] // 2 * shape[2], 1, shape[2])


def test_expert_half_preserves_standard_layout_and_reports_partial_boundary_page():
    shape = (6, 256, 48)
    plan = ugpu_weights.plan_packed_weight_layout(shape, mode="expert_half", granularity=16384)
    source = torch.randint(0, 256, shape, dtype=torch.uint8)
    destination = torch.empty_like(source)
    ugpu_weights.reorder_packed_weight(source, destination, plan)
    torch.testing.assert_close(source, destination, rtol=0, atol=0)
    assert plan.target_shape == shape
    assert plan.tensor_offset == 0
    assert plan.boundary_spill_bytes == 4096
    assert plan.die1_offset == 32768
    assert plan.spans == ((0, 0, 32768), (1, 32768, 49152))


@pytest.mark.parametrize(
    "shape,mode",
    [((2, 16, 64), "expert_half"), ((4, 255, 64), "n_split"), ((2, 512, 64), "bad")],
)
def test_layout_rejects_unsafe_shapes_before_cuda(shape, mode):
    with pytest.raises(ValueError):
        ugpu_weights.plan_packed_weight_layout(shape, mode=mode, granularity=4096)


@pytest.mark.parametrize("mode", ["expert_half", "n_split"])
def test_four_tensor_placement_preserves_bytes_and_explicit_close_is_idempotent(mode):
    source = packed_weights()
    before = tuple(t.clone() for t in source)
    driver = MockVmm()
    owner = ugpu_weights._place_weights(source, mode=mode, driver=driver)
    tensors = (owner.fc1_weight, owner.fc1_weight_sf, owner.fc2_weight, owner.fc2_weight_sf)
    plans = [
        ugpu_weights.plan_packed_weight_layout(tuple(t.shape), mode=mode, granularity=driver.gran)
        for t in source
    ]
    for original, old_copy, placed, plan in zip(source, before, tensors, plans):
        expected = torch.empty(plan.target_shape, dtype=torch.uint8)
        ugpu_weights.reorder_packed_weight(original, expected, plan)
        torch.testing.assert_close(placed, expected, rtol=0, atol=0)
        torch.testing.assert_close(original, old_copy, rtol=0, atol=0)
        assert original.untyped_storage().data_ptr() != placed.untyped_storage().data_ptr()
    assert driver.counts["locality"] == sum(p.reserved_bytes // p.granularity for p in plans)
    owner.close()
    assert owner.closed
    driver.assert_empty()
    assert driver.calls.index("synchronize") < driver.calls.index("unmap")
    previous_calls = driver.calls[:]
    owner.close()
    assert driver.calls == previous_calls
    with pytest.raises(RuntimeError, match="not live"):
        _ = owner.fc1_weight


@pytest.mark.parametrize("operation,index", [("create", 2), ("alias", 4)])
def test_failed_allocation_unwinds_this_and_all_prior_tensors(operation, index):
    driver = MockVmm(fail_operation=operation, fail_index=index)
    with pytest.raises(RuntimeError, match=f"injected {operation}"):
        ugpu_weights._place_weights(packed_weights(), mode="expert_half", driver=driver)
    driver.assert_empty()
    if operation == "alias":
        # Earlier tensors were already copied: finish that work before unmapping.
        assert driver.calls.index("synchronize") < driver.calls.index("unmap")


def test_wrong_locality_is_a_failure_not_an_unverified_success():
    driver = MockVmm()
    driver.locality = lambda address: 1
    with pytest.raises(RuntimeError, match="expected die 0, got 1"):
        ugpu_weights._place_weights(packed_weights(), mode="expert_half", driver=driver)
    driver.assert_empty()
    assert "alias" not in driver.calls


def test_discarding_owner_cannot_unmap_a_tensor_alias_or_captured_address():
    driver = MockVmm()
    owner = ugpu_weights._place_weights(packed_weights(), mode="expert_half", driver=driver)
    alias = owner.fc1_weight.view(-1)
    expected = alias.clone()
    with pytest.warns(ResourceWarning, match="graph/alias lifetime is unknown"):
        del owner
        gc.collect()
    torch.testing.assert_close(alias, expected, rtol=0, atol=0)
    assert "unmap" not in driver.calls
    assert driver.addresses and driver.handles and driver.mappings


def test_reorder_rejects_aliases_noncontiguous_and_dtype_mismatches():
    source = torch.zeros((4, 512, 64), dtype=torch.uint8)
    plan = ugpu_weights.plan_packed_weight_layout(source.shape, mode="n_split", granularity=4096)
    with pytest.raises(ValueError, match="distinct destination"):
        ugpu_weights.reorder_packed_weight(source, source.view(plan.target_shape), plan)
    with pytest.raises(ValueError, match="source"):
        ugpu_weights.reorder_packed_weight(
            source.float(), torch.empty(plan.target_shape, dtype=torch.uint8), plan
        )
    with pytest.raises(ValueError, match="destination"):
        ugpu_weights.reorder_packed_weight(
            source, torch.empty((8, 64, 256), dtype=torch.uint8).transpose(1, 2), plan
        )


def test_driver_out_of_memory_is_distinguished_from_other_errors() -> None:
    check = ugpu_weights._CudaVmm._check
    assert check((0, 7), "cuMemCreate") == 7
    with pytest.raises(ugpu_weights.LocalizedAllocationOutOfMemory, match="status 2"):
        check((2, None), "cuMemCreate")
    with pytest.raises(RuntimeError, match="status 1") as error:
        check((1, None), "cuMemMap")
    assert not isinstance(error.value, ugpu_weights.LocalizedAllocationOutOfMemory)

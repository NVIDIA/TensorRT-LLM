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
"""CPU fixtures and simulated VMM allocations for MegaMoE uGPU tests.

This module contains no tests. The ``test_`` prefix lets CBTS find direct importers.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _torch.moe.moe_test_utils import MoeTestFamily

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl, ugpu_weights
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as backend_module
from tensorrt_llm.mapping import Mapping


class MockVmm:
    """Track driver resources while the placed tensor uses real CPU storage."""

    def __init__(
        self, *, granularity=4096, fail_operation=None, fail_index=1, fail_error=RuntimeError
    ):
        self.gran = granularity
        self.fail_operation = fail_operation
        self.fail_index = fail_index
        self.fail_error = fail_error
        self.counts = {}
        self.calls = []
        self.addresses = {}
        self.handles = {}
        self.mappings = {}
        self.next_address = 0x400000
        self.next_handle = 1

    def _call(self, operation):
        self.calls.append(operation)
        self.counts[operation] = self.counts.get(operation, 0) + 1
        if operation == self.fail_operation and self.counts[operation] == self.fail_index:
            raise self.fail_error(f"injected {operation} failure")

    def granularity(self):
        self._call("granularity")
        return self.gran

    def reserve(self, size, granularity):
        self._call("reserve")
        assert size % granularity == 0
        address = self.next_address
        self.next_address += size
        self.addresses[address] = size
        return address

    def create(self, size, die):
        self._call("create")
        handle = self.next_handle
        self.next_handle += 1
        self.handles[handle] = (size, die)
        return handle

    def map(self, address, size, handle):
        self._call("map")
        assert self.handles[handle][0] == size
        self.mappings[address] = (size, handle)

    def allow_access(self, address, size):
        self._call("access")
        assert self.addresses[address] == size

    def alias(self, address, size):
        self._call("alias")
        assert self.addresses[address] == size
        return torch.empty(size, dtype=torch.uint8)

    def locality(self, address):
        self._call("locality")
        for base, (size, handle) in self.mappings.items():
            if base <= address < base + size:
                return self.handles[handle][1]
        raise RuntimeError("unmapped locality probe")

    def synchronize(self):
        self._call("synchronize")

    def unmap(self, address, size):
        self._call("unmap")
        assert self.mappings[address][0] == size
        del self.mappings[address]

    def release(self, handle):
        self._call("release")
        assert all(mapping[1] != handle for mapping in self.mappings.values())
        del self.handles[handle]

    def free_address(self, address, size):
        self._call("free_address")
        assert self.addresses[address] == size
        assert all(not address <= base < address + size for base in self.mappings)
        del self.addresses[address]

    def assert_empty(self):
        assert not self.addresses
        assert not self.handles
        assert not self.mappings


def packed_weights(experts=4):
    generator = torch.Generator().manual_seed(421)
    return tuple(
        torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)
        for shape in (
            (experts, 1024, 512),
            (experts, 65536),
            (experts, 1024, 256),
            (experts, 32768),
        )
    )


_PACKED_SHAPES = ((2, 1024, 512), (2, 65536), (2, 1024, 256), (2, 32768))


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace the CUDA/driver boundaries; record placement calls."""
    driver = MockVmm(granularity=128)
    state = SimpleNamespace(driver=driver, placements=[])

    def place(*tensors: torch.Tensor, mode: str) -> ugpu_weights.LocalizedMegaMoEWeights:
        state.placements.append(mode)
        return ugpu_weights._place_weights(
            tuple(t.detach() for t in tensors), mode=mode, driver=driver
        )

    monkeypatch.delenv("MEGAMOE_UGPU_LAYOUT", raising=False)
    monkeypatch.delenv("MEGAMOE_COMBINE_FORMAT", raising=False)
    monkeypatch.delenv("MEGAMOE_TACTIC_AUTOTUNE", raising=False)
    monkeypatch.setattr(backend_module, "get_sm_version", lambda: 107)
    monkeypatch.setattr(backend_module, "localize_megamoe_weights", place)
    state.die_mask_calls = 0

    def die_smid_mask() -> None:
        state.die_mask_calls += 1

    monkeypatch.setattr(backend_module, "_megamoe_ugpu_die_smid_mask", die_smid_mask)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    state.empty_cache = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", state.empty_cache)
    return state


def _backend(cls: type = MegaMoECuteDsl, **config) -> MegaMoECuteDsl:
    model_config = ModelConfig(
        mapping=Mapping(world_size=1, rank=0, tp_size=1, moe_tp_size=1, moe_ep_size=1),
        moe_backend=MoeTestFamily.MEGAMOE_CUTEDSL.value,
        skip_create_weights_in_init=True,
        **config,
    )
    return cls(
        routing_method=RenormalizeMoeRoutingMethod(top_k=2),
        num_experts=8,
        hidden_size=512,
        intermediate_size=512,
        dtype=torch.bfloat16,
        model_config=model_config,
        init_load_balancer=False,
    )


def _packed(backend: MegaMoECuteDsl) -> dict:
    """Register a packed bank and per-expert vectors as normal loading would."""
    generator = torch.Generator().manual_seed(7)
    for name, shape in zip(backend._UGPU_PACKED_PARAMS, _PACKED_SHAPES):
        data = torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)
        backend.register_parameter(name, torch.nn.Parameter(data, requires_grad=False))
    for name in ("fc31_alpha", "fc2_alpha", "fc1_norm_const"):
        backend.register_parameter(name, torch.nn.Parameter(torch.ones(2), requires_grad=False))
    backend.quant_method = SimpleNamespace(transform_weights=Mock(), cache_derived_state=Mock())
    return {name: getattr(backend, name) for name in backend._UGPU_PACKED_PARAMS}


def _localized(env: SimpleNamespace, layout: str = "n_split") -> MegaMoECuteDsl:
    backend = _backend()
    backend.ep_size = 2
    backend._configure_ugpu_localization(layout)
    return backend

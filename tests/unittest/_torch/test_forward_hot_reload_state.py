# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""State ownership tests, runnable without a native TRT-LLM installation."""

import gc
import importlib.util
import pathlib
import unittest
import weakref
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

try:
    import pytest

    pytestmark = pytest.mark.cpu_only
except ImportError:
    pass

try:
    import torch
except ImportError:  # The owner walk needs torch; the transfer checks do not.
    torch = None

PATH = pathlib.Path(__file__).resolve().parents[3] / (
    "tensorrt_llm/_torch/pyexecutor/forward_hot_reload_state.py"
)


class StopConfig:
    """Stands in for the engine's ModelConfig: the walk must not enter it."""

    __module__ = "tensorrt_llm._torch.model_config"  # otherwise entered like any trtllm object


def load_state():
    """A fresh state module (its own owner registry) whose walk stops at StopConfig."""
    spec = importlib.util.spec_from_file_location("reload_state_test", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._walk_stop_types = lambda: (StopConfig,)
    return module


class DuckOwner:
    """An owner by duck typing: its class implements the reset hook."""

    def reset_forward_hot_reload_state(self):
        pass


@unittest.skipIf(torch is None, "owner discovery walks torch modules")
class OwnerWalkTests(unittest.TestCase):
    def test_walk_enters_model_objects_and_containers(self):
        state = load_state()

        class Ring(state.ResettableForwardState):
            def __init__(self):
                self.hist = torch.zeros(4)

            def reset_forward_hot_reload_state(self):
                self.hist.zero_()

        @dataclass
        class DataclassOwner(state.ResettableForwardState):
            buf: torch.Tensor

            def reset_forward_hot_reload_state(self):
                self.buf.zero_()

        dc_owner = DataclassOwner(buf=torch.ones(2))
        self.assertIn(dc_owner, state.registered_forward_state_owners())

        Helper = type("Helper", (), {"__module__": "_trtllm_forward_candidate_abc_123"})
        Step = type("Step", (), {"__module__": "tensorrt_llm._torch.example"})
        ring, by_name, queued, in_candidate, in_step, provided = (
            Ring(),
            DuckOwner(),
            DuckOwner(),
            DuckOwner(),
            DuckOwner(),
            DuckOwner(),
        )
        state.register_forward_state_provider(lambda obj: provided if hasattr(obj, "tbl") else None)
        core = torch.nn.Module()
        core.layer = torch.nn.Module()
        core.layer.ring = ring
        core.tables = {"by_name": [by_name]}
        core.history = deque([queued])
        core.helper, core.step = Helper(), Step()
        core.helper.owner, core.step.owner = in_candidate, in_step
        core.tbl = core.layer.tbl = torch.zeros(1)  # one provider owner, found once
        owners = state.forward_state_owners(core)
        self.assertEqual(
            sorted(map(id, owners)),
            sorted(map(id, (ring, by_name, queued, in_candidate, in_step, provided))),
        )
        self.assertIn(ring, state.registered_forward_state_owners())
        self.assertEqual(state.forward_state_tensors(ring), (ring.hist,))
        ring.hist.fill_(1)
        state.reset_forward_state(owners)
        self.assertFalse(ring.hist.any())

    def test_walk_skips_excluded_config_and_library_objects(self):
        state = load_state()
        manager = torch.nn.Module()  # excluded: neither entered nor returned
        manager.owner = DuckOwner()
        core = torch.nn.Module()
        core.manager = manager
        core.model_config = StopConfig()
        core.model_config.owner = DuckOwner()
        core.holder = SimpleNamespace(owner=DuckOwner())  # neither a module nor tensorrt_llm's
        self.assertEqual(state.forward_state_owners(core, exclude=[manager]), [])


class TransfersIdleTests(unittest.TestCase):
    def test_owner_cleanup_does_not_evict_reused_id(self):
        state = load_state()

        class SimpleOwner(state.ResettableForwardState):
            def reset_forward_hot_reload_state(self):
                pass

        old = SimpleOwner()
        key = id(old)
        old_ref = state._OWNERS[key]
        new = SimpleOwner()
        # Simulate id() reuse: a newer owner is stored at the same key before
        # the old weakref cleanup callback runs; keep old_ref alive so its callback fires.
        new_ref = weakref.ref(new)
        state._OWNERS[key] = new_ref
        del old
        gc.collect()
        self.assertIsNone(old_ref())
        self.assertIs(state._OWNERS.get(key), new_ref)
        self.assertIn(new, state.registered_forward_state_owners())

    def test_every_transfer_owner_blocks_the_drain(self):
        state = load_state()
        busy = {
            "_pending_transfer_responses": [object()],
            "_pending_response_terminations": [object()],
            "kv_cache_transceiver": SimpleNamespace(is_forward_hot_reload_idle=lambda: False),
            "async_transfer_manager": SimpleNamespace(has_any_inflight_requests=lambda: True),
            "disagg": SimpleNamespace(has_retiring_gen_receives=True),
            "_has_pending_context_retirement": lambda: True,
        }
        idle = {
            "kv_cache_transceiver": SimpleNamespace(is_forward_hot_reload_idle=lambda: True),
            "async_transfer_manager": SimpleNamespace(has_any_inflight_requests=lambda: False),
            "disagg": SimpleNamespace(has_retiring_gen_receives=False),
            "_has_pending_context_retirement": lambda: False,
        }
        self.assertTrue(state.transfers_idle(SimpleNamespace(**idle)))
        for name, value in busy.items():
            with self.subTest(name):
                self.assertFalse(
                    state.transfers_idle(SimpleNamespace(**dict(idle, **{name: value})))
                )


if __name__ == "__main__":
    unittest.main()

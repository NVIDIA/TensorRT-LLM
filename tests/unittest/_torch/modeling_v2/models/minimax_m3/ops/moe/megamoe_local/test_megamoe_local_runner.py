# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU test for the MiniMax-M3.1 MegaMoE local runner: FASTLAUNCH never replays a launch recorded against
workspaces that died, were recycled or were fenced again."""

import weakref

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.megamoe_local import (
    local_impl as local_mod,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.megamoe_local import local_runner
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as megamoe_op

pytestmark = pytest.mark.cpu_only


class _Fences:
    """The op's fence registry for one workspace pairing: ``fence`` fences a fresh allocation of both workspaces at
    the pairing's addresses, as the op does before a launch on an unfenced pairing."""

    key = ("local", "shared", 2, "proto")
    storages = None

    def fence(self, fresh=True):
        if fresh:
            self.storages = (torch.zeros(1).untyped_storage(), torch.zeros(1).untyped_storage())
        megamoe_op._MEGAMOE_FENCED_KEYS.add(self.key)
        megamoe_op._MEGAMOE_FENCED_KEY_WS_REFS[self.key] = tuple(
            weakref.ref(s) for s in self.storages
        )


@pytest.mark.parametrize(
    "invalidate",
    [
        lambda f: setattr(f, "storages", None),  # the recorded workspaces died
        lambda f: (
            setattr(f, "storages", None),
            f.fence(),
        ),  # new workspaces fenced at the same addresses
        lambda f: f.fence(fresh=False),  # the same pairing fenced again
    ],
    ids=["workspace_died", "recycled_address", "refenced_pairing"],
)
def test_fastlaunch_never_replays_a_stale_launch(monkeypatch, invalidate):
    backend = local_mod.TrtllmCutedslMegaMoeLocalNvfp4Impl.__new__(
        local_mod.TrtllmCutedslMegaMoeLocalNvfp4Impl
    )
    backend._fast_launch_enabled = True
    backend._fast_launches = {}
    backend._in_kernel_reduce_buckets = {}
    backend._shared_expert = None
    backend.tactic_autotune = False
    monkeypatch.setattr(backend, "_fast_launch_key", lambda **kw: ("bucket", 128), raising=False)
    monkeypatch.setattr(backend, "_fast_relaunch", lambda launch, **kw: "replayed", raising=False)
    monkeypatch.setattr(megamoe_op, "_MEGAMOE_FENCED_KEYS", set())
    monkeypatch.setattr(megamoe_op, "_MEGAMOE_FENCED_KEY_WS_REFS", {})
    monkeypatch.setattr(local_runner, "local_runner_class", lambda: None)
    fences = _Fences()

    def stock_launch(self, **kwargs):
        """The stock launch path: fences an unfenced pairing and records a launch when armed."""
        if not megamoe_op._megamoe_fence_key_live(fences.key):
            fences.fence()
        if getattr(local_runner._LAST_LAUNCH, "armed", False):
            local_runner._LAST_LAUNCH.armed = False
            local_runner._LAST_LAUNCH.launch = local_runner.RecordedLaunch(
                compiled=None,
                launch_kwargs={"output_activation": None},
                fence_key=fences.key,
                fence_refs=megamoe_op._MEGAMOE_FENCED_KEY_WS_REFS.get(fences.key),
            )
        return "op"

    monkeypatch.setattr(
        local_mod.TrtllmCutedslMegaMoeNvfp4Impl, "_launch_megamoe_kernel", stock_launch
    )
    names = (
        "activation",
        "activation_sf",
        "topk_idx",
        "topk_weights",
        "combine_output",
        "shared_workspace",
    )
    buffers = {name: torch.zeros(4, dtype=torch.uint8) for name in names}

    def launch():
        return backend._launch_megamoe_kernel(
            num_tokens=3, hidden=8, output_dtype=torch.bfloat16, launch_max_T=128, **buffers
        )

    assert launch() == "op"
    invalidate(fences)
    assert launch() == "op"
    # The op path fenced the pairing and recorded the launch again.
    assert launch() == "replayed"

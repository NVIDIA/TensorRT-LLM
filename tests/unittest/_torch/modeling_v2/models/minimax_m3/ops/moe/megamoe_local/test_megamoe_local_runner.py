# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the MiniMax-M3.1 MegaMoE local backend: FASTLAUNCH never replays a launch recorded against
workspaces that died, were recycled or were fenced again, and the stock run_moe takes the backend's staging."""

import weakref
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.megamoe_local import (
    local_impl as local_mod,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.megamoe_local import local_runner
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as megamoe_op
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm

pytestmark = pytest.mark.cpu_only


def _local_backend() -> local_mod.TrtllmCutedslMegaMoeLocalNvfp4Impl:
    impl = local_mod.TrtllmCutedslMegaMoeLocalNvfp4Impl
    backend = impl.__new__(impl)
    torch.nn.Module.__init__(backend)
    return backend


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
    backend = _local_backend()
    backend._fast_launch_enabled = True
    backend._fast_launches = {}
    backend._in_kernel_reduce_buckets = {}
    backend._shared_expert = None
    backend.tactic_autotune = False
    monkeypatch.setattr(backend, "_fast_launch_key", lambda **kw: ("bucket", 128), raising=False)
    events = []

    def replay(launch, **kwargs):
        events.append("replay")
        return "replayed"

    monkeypatch.setattr(backend, "_fast_relaunch", replay, raising=False)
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

    def launch(**kwargs):
        return backend._launch_megamoe_kernel(
            num_tokens=3,
            hidden=8,
            output_dtype=torch.bfloat16,
            launch_max_T=128,
            **buffers,
            **kwargs,
        )

    assert launch() == "op"
    invalidate(fences)
    assert launch() == "op"
    # The op path fenced the pairing and recorded the launch again.
    assert launch(before_launch=lambda: events.append("before_launch")) == "replayed"
    assert events == ["before_launch", "replay"]


ROWS = 3


def _staging_backend(monkeypatch):
    """The backend on CPU buckets of 8 rows; returns it, its buffers, the launches and the route-staging calls."""
    backend = _local_backend()
    for name, value in dict(
        _active_launch_max_tokens=None,
        _active_launch_output_dtype=None,
        _quantized_into=None,
        _prestaged=None,
        _handed_out_route_staging=None,
        _shared_expert=None,
        _slot_of_expert=None,
        _padding_drop_buckets=set(),
        _genphase_direct_input_buckets=set(),
        _maxt_buckets=(8,),
        max_num_tokens=8,
        ep_size=1,
        ep_rank=0,
        tactic_autotune=False,
        _topk_idx_dtype=torch.int32,
        _weights_created=True,
        quant_method=object(),
        layer_load_balancer=None,
        hidden_size=64,
        intermediate_size_per_partition=128,
        expert_size_per_partition=2,
        _launch_buffers={},
        _last_staged_T={},
        _pad_mask=None,
        apply_topk_in_fc1=False,
    ).items():
        setattr(backend, name, value)
    bufs = mm._MegaMoeBuffers(
        activation=torch.zeros(8, 32, dtype=torch.uint8),
        activation_sf=torch.zeros(8, 4, dtype=torch.uint8),
        topk_weights=torch.zeros(8, 2),
        combine_output=torch.zeros(8, 2, 64, dtype=torch.bfloat16),
        shared_workspace=torch.zeros(1, dtype=torch.uint8),
        peer_offsets=(0,),
        topk_idx_local=torch.zeros(8, 2, dtype=torch.int32),
    )
    launches = []
    backend._build_buffers = lambda **kw: bufs
    backend._build_weight_view = lambda: None
    backend._launch_megamoe_kernel = lambda **kw: launches.append(kw)
    stage_routes = Mock(wraps=torch.ops.trtllm.megamoe_stage_routes)
    monkeypatch.setattr(torch.ops.trtllm, "megamoe_stage_routes", stage_routes)
    return backend, bufs, launches, stage_routes.call_args_list


def _run(backend, ids, weights, x, x_sf):
    backend.set_adaptive_launch_tokens(8, output_dtype=torch.bfloat16)
    backend.run_moe(
        MoERunContext(
            token_selected_experts=ids,
            token_final_scales=weights,
            x=x,
            x_sf=x_sf,
            output_dtype=torch.bfloat16,
        )
    )


def test_run_moe_launches_the_route_quant_seat_without_staging_it(monkeypatch):
    backend, bufs, launches, stage_calls = _staging_backend(monkeypatch)
    _run(backend, *backend._staged_route_quant(bufs, bufs.topk_weights[:, :2], 8, ROWS))
    assert not stage_calls
    (launch,) = launches
    assert launch["staged_inputs"] and launch["num_tokens"] == ROWS
    assert launch["topk_idx"] is bufs.topk_idx_local and launch["activation"] is bufs.activation


def test_run_moe_stages_inputs_the_seat_did_not_write(monkeypatch):
    backend, bufs, launches, stage_calls = _staging_backend(monkeypatch)
    x = torch.full((ROWS, 32), 7, dtype=torch.uint8)
    x_sf = torch.full((ROWS, 4), 5, dtype=torch.uint8)
    ids = torch.ones(ROWS, 2, dtype=torch.int32)
    weights = torch.ones(ROWS, 2)
    # Reject the mask before staging and discard it so the next launch can proceed.
    backend.set_pad_mask(torch.ones(ROWS + 1, dtype=torch.uint8))
    with pytest.raises(ValueError, match=rf"pad mask has {ROWS + 1} rows, the launch {ROWS}"):
        _run(backend, ids, weights, x, x_sf)
    assert not stage_calls and not launches
    _run(backend, ids, weights, x, x_sf)
    assert len(stage_calls) == 1 and len(launches) == 1
    assert torch.equal(bufs.activation[:ROWS], x) and torch.equal(bufs.activation_sf[:ROWS], x_sf)


def test_local_runner_requires_complete_router_logits() -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.moe.fused_moe.moe_scheduler import FusedCommMoEScheduler

    # The stock backend would accept partial logits with route-quant fusion enabled.
    backend = _local_backend()
    backend._fuses_route_quant = True
    moe = SimpleNamespace(
        backend=backend,
        layer_load_balancer=None,
        apply_router_weight_on_input=False,
        _using_dynamic_load_balancer=lambda: False,
        _load_balancer_uses_replica_plan=lambda: False,
    )
    assert not FusedCommMoEScheduler(moe).routes_from_logit_partials(None)

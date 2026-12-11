# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_ROUTER_EMIT on the MiniMax-M3.1 DEP target's router fold (``router_fold.py``), CPU only.

- Only a backend at 8 ranks takes the emit, from bucket 64: the boundary stage then carries the backend's emit
  arguments (else the decline is logged), the seat notes the emit for the launch, and the install tells the backend
  its floor.
- A fold site whose backend may emit never joins with the plain event, and an emitting stage is not the late-sum route
  launch (the emit op takes no ``fold_late_low``).
"""

import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        router_fold as rf,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only

H = 6144


class _Backend:
    """The MegaMoE local backend's seat and emit surface, on CPU tensors."""

    def __init__(self, ep_size=8, bucket=128, reason=None, top_k=4):
        self.ep_size, self.bucket, self.reason = ep_size, bucket, reason
        self._active_launch_max_tokens = None
        self._prestaged_route_quant = None
        impl = types.SimpleNamespace(top_k=top_k, routed_scaling_factor=2.5)
        self.routing_method = types.SimpleNamespace(
            routing_impl=impl, e_score_correction_bias=torch.zeros(128)
        )
        self.fc31_input_scale = torch.ones(1)
        self.bufs = types.SimpleNamespace(
            activation=torch.zeros(bucket, H // 2, dtype=torch.uint8),
            activation_sf=torch.zeros(bucket, H // 16, dtype=torch.uint8),
            topk_idx_local=torch.zeros(bucket, top_k, dtype=torch.int32),
            topk_weights=torch.zeros(bucket, top_k + 1),
            shared_workspace=torch.zeros(16, dtype=torch.uint8),
        )
        self.args = ([0, 64], [1] * 9)
        self.noted = []
        self.min_bucket = "unset"

    def _route_quant_decline_reason(self, x, logits):
        return None

    def _select_launch_max_tokens(self, rows):
        return self.bucket

    def _rq_fold_decline_reason(self, x, logits, launch_max_t):
        return "the fenceless exchange is on"

    def _acquire_buffers(self, *, top_k, hidden, device, output_dtype, launch_max_T):
        assert launch_max_T == self.bucket
        return self.bufs

    def _staged_route_quant(self, bufs, topk_weights, launch_max_t, num_tokens):
        return (bufs.topk_idx_local[:num_tokens], topk_weights[:num_tokens])

    def norm_emit_args(self, bufs, launch_max_t, top_k, num_experts):
        assert bufs is self.bufs and (launch_max_t, top_k, num_experts) == (self.bucket, 4, 128)
        return (self.reason, None) if self.reason else (None, self.args)

    def note_norm_emit(self, stage, rows, launch_max_t, shared_workspace):
        self.noted.append((stage, rows, launch_max_t, shared_workspace))

    def set_norm_emit_min_bucket(self, min_bucket):
        self.min_bucket = min_bucket


def _site(backend, rows=80):
    site = rf.FoldSite(torch.zeros(3 * 4, 8192 + H, dtype=torch.bfloat16), 4)
    site.backend = backend
    site.max_rows = rows
    return site


@pytest.fixture
def ops(monkeypatch):
    monkeypatch.setattr(rf, "route_op", lambda: object())
    monkeypatch.setattr(rf, "emit_op", lambda: object())
    monkeypatch.setattr(rf, "_route_takes_late_low", lambda: True)
    rf._LOGGED.clear()


def test_emit_floor_is_8_ranks_from_bucket_64():
    assert rf.emit_min_bucket(8) == 64
    for other in (0, 2, 4, 16, 32):
        assert rf.emit_min_bucket(other) is None


def test_emit_stage_at_8_ranks_and_its_seat(ops):
    x, logits = torch.zeros(80, H, dtype=torch.bfloat16), torch.zeros(80, 128)
    backend = _Backend()
    site = _site(backend)
    stage = rf.boundary_stage(site, x, logits)
    assert stage.emit_args is backend.args
    stage.seat(site, x, logits)
    assert backend.noted == [(backend.bufs.topk_idx_local, 80, 128, backend.bufs.shared_workspace)]
    for other in (4, 16, 32):
        assert rf.boundary_stage(_site(_Backend(ep_size=other)), x, logits).emit_args is None


def test_emit_declines(ops, monkeypatch):
    x, logits = torch.zeros(32, H, dtype=torch.bfloat16), torch.zeros(32, 128)
    backend = _Backend(bucket=32)
    site = _site(backend, rows=32)
    stage = rf.boundary_stage(site, x, logits)
    assert stage.emit_args is None and ("emit declined", "bucket 32 is below 64") in rf._LOGGED
    stage.seat(site, x, logits)
    assert backend.noted == []
    x, logits = torch.zeros(80, H, dtype=torch.bfloat16), torch.zeros(80, 128)
    backend = _Backend(reason="no fenceless launch yet")
    assert rf.boundary_stage(_site(backend), x, logits).emit_args is None
    assert ("emit declined", "no fenceless launch yet") in rf._LOGGED
    empty = torch.zeros(0, H, dtype=torch.bfloat16)
    assert rf.boundary_stage(_site(_Backend()), empty, logits[:0]).emit_args is None
    assert ("emit declined", "no rows") in rf._LOGGED
    monkeypatch.setattr(rf, "emit_op", lambda: None)
    assert rf.boundary_stage(_site(_Backend()), x, logits).emit_args is None
    assert ("emit declined", "the emit op is not built") in rf._LOGGED


def test_an_emitting_backend_keeps_the_full_join(ops):
    # The emit op takes no fold_late_low: a site whose backend may emit never joins with the plain event.
    for rows in (8, 24, 40, 64):
        assert not rf.fold_plain_join_high(_site(_Backend(ep_size=8)), rows)
        assert not rf.fold_plain_join_mid(_site(_Backend(ep_size=8)), rows)
    assert rf.fold_plain_join_high(_site(_Backend(ep_size=32)), 40)
    x, logits = torch.zeros(80, H, dtype=torch.bfloat16), torch.zeros(80, 128)
    site = _site(_Backend())
    stage = rf.boundary_stage(site, x, logits)
    site.plain_join = True
    assert stage.emit_args is not None and not rf._late_route(site, stage, 80)


def test_emit_engagement_and_size(ops, monkeypatch):
    assert "from bucket 64" in rf.emit_engagement(57, 8)
    assert rf.emit_engagement(57, 32).startswith("off (the token communication sends itself at 32")
    assert rf.emit_engagement(0, 8) == "off (no fold site)"
    layers = [types.SimpleNamespace() for _ in range(2)]
    monkeypatch.setattr(rf, "sites", lambda ls: [_site(_Backend(ep_size=8)) for _ in ls])
    assert rf.emit_ep_size(layers) == 8
    monkeypatch.setattr(rf, "sites", lambda ls: [_site(_Backend(ep_size=s)) for s in (8, 32)])
    assert rf.emit_ep_size(layers) == 0
    monkeypatch.setattr(rf, "emit_op", lambda: None)
    assert rf.emit_engagement(57, 8).startswith("off (the emit op is not built")
